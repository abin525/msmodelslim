#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

adaptive_context.cache_store
============================

三级缓存调度器 :class:`TieredCacheStore`，实现 :class:`IValidatedState`
（即 ``MutableMapping`` 协议），对上层提供与 :class:`ValidatedDict` 完全一致的
``__getitem__/__setitem__/__delitem__/__iter__/__len__`` 用法。

写入流程：校验 → 选层 → 驱逐旧值 → 写入 → 更新索引/容量。
读取流程：定位层 → 读取 → （state 读时提升）→ 返回。
删除流程：定位层 → 删除 → 回退容量。

多个 :class:`TieredCacheStore` 实例可共享同一组 :class:`StorageTier` 与
:class:`CapacityMonitor`（全局容量），通过 ``store_id`` 前缀隔离键空间。
"""

import uuid
import threading
from typing import Any, Dict, Optional


from msmodelslim.core.context.interface import IValidatedState
from msmodelslim.core.context.base import _validate_namespace_value
from msmodelslim.utils.distributed import is_rank_zero
from msmodelslim.utils.logging import get_logger

from .capacity_monitor import (
    CapacityMonitor,
    DEVICE_TIER,
    MEMORY_TIER,
    DISK_TIER,
)
from .storage_tier import StorageTier

logger = get_logger("msmodelslim.core.context.adaptive_context")

_INDEXEntry = tuple  # (tier_name: str, size: int, is_tensor: bool)


class TieredCacheStore(IValidatedState):
    """三级缓存调度器。

    Args:
        tiers: ``{"device": StorageTier, "memory": StorageTier, "disk": StorageTier}``。
        monitor: 共享的 :class:`CapacityMonitor`。
        promote_on_read: 读时是否提升至更高层（state=True, debug=False）。
        write_low_first: 写入是否优先低级层（debug=True, state=False）。
        store_id: 键空间隔离标识；留空则自动生成。同一组 tiers 下不同 store 需不同 id。
    """

    def __init__(
        self,
        tiers: Dict[str, StorageTier],
        monitor: CapacityMonitor,
        promote_on_read: bool = True,
        write_low_first: bool = False,
        store_id: Optional[str] = None,
    ) -> None:
        self._tiers = tiers
        self._monitor = monitor
        self._promote_on_read = promote_on_read
        self._write_low_first = write_low_first
        self._store_id = store_id or uuid.uuid4().hex
        self._index: Dict[str, _INDEXEntry] = {}
        self._lock = threading.RLock()

    def _internal_key(self, key: str) -> str:
        return "%s::%s" % (self._store_id, key)

    def __setitem__(self, key, value) -> None:
        _validate_namespace_value(value, allow_npu_tensor=True)
        size = self._monitor.sizeof(value)
        is_tensor = self._monitor.is_tensor(value)
        # select_tier 读共享容量状态（StorageTier.used），须在锁内与驱逐/写入串行，
        # 避免并发选层竞态（两线程同时选同一层导致真实超容）；与 LocalTieredCacheStore 一致
        with self._lock:
            tier = self._monitor.select_tier_with_policy(value, size, self._write_low_first)
            self._evict_existing(key)
            self._tiers[tier].put(self._internal_key(key), value)
            self._monitor.acquire(tier, size)
            self._index[key] = (tier, size, is_tensor)

    def __getitem__(self, key):
        with self._lock:
            if key not in self._index:
                raise KeyError(key)
            tier_name, size, is_tensor = self._index[key]
            value = self._tiers[tier_name].get(self._internal_key(key))
            if self._promote_on_read:
                self._try_promote(key, value, tier_name, size, is_tensor)
            return value

    def __delitem__(self, key) -> None:
        with self._lock:
            if key not in self._index:
                raise KeyError(key)
            tier_name, size, _ = self._index.pop(key)
            self._tiers[tier_name].delete(self._internal_key(key))
            self._monitor.release(tier_name, size)

    def __iter__(self):
        with self._lock:
            return iter(list(self._index))

    def __len__(self) -> int:
        with self._lock:
            return len(self._index)

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._index

    def _evict_existing(self, key: str) -> None:
        if key not in self._index:
            return
        tier_name, size, _ = self._index.pop(key)
        if self._tiers[tier_name].contains(self._internal_key(key)):
            self._tiers[tier_name].delete(self._internal_key(key))
        self._monitor.release(tier_name, size)

    def _try_promote(self, key: str, value: Any, cur_tier: str, size: int, is_tensor: bool) -> None:
        target = self._monitor.best_available_tier(is_tensor, size)
        if not target or target == cur_tier:
            return
        # device 仅允许张量；非张量不能提升到 device
        if target == DEVICE_TIER and not is_tensor:
            return
        old_internal = self._internal_key(key)
        # 先写后删：put 失败时旧数据仍在原层，仅放弃本次提升（提升是读时优化，不应破坏语义）
        try:
            self._tiers[target].put(old_internal, value)
        except Exception as exc:
            logger.warning(
                "promote key=%s from %s to %s failed, keep in %s: %s",
                key,
                cur_tier,
                target,
                cur_tier,
                exc,
            )
            return
        self._monitor.acquire(target, size)
        self._index[key] = (target, size, is_tensor)
        # delete 成功才 release：失败时残留副本仍占旧层空间，保留账目避免漏减导致超容
        try:
            self._tiers[cur_tier].delete(old_internal)
            self._monitor.release(cur_tier, size)
        except Exception as exc:
            logger.warning(
                "promote key=%s: delete stale copy in %s failed: %s",
                key,
                cur_tier,
                exc,
            )

    def keys(self):
        with self._lock:
            return list(self._index.keys())

    def items(self):
        for key in list(self._index):
            yield key, self[key]

    def values(self):
        for key in list(self._index):
            yield self[key]

    def __repr__(self) -> str:
        return "%s(store_id=%s, keys=%d)" % (self.__class__.__name__, self._store_id, len(self._index))


class DebugTieredStore(TieredCacheStore):
    """debug 变体：写少读多 → 写低优先、读不提升；仅 rank0 写入。

    构造时固定 ``promote_on_read=False, write_low_first=True``，并在
    ``__setitem__`` 增加 ``enable_debug and is_rank_zero()`` 守卫（与现有
    :class:`DebugDict` 一致）。
    """

    def __init__(
        self,
        tiers: Dict[str, StorageTier],
        monitor: CapacityMonitor,
        enable_debug: bool,
        store_id: Optional[str] = None,
    ) -> None:
        super().__init__(
            tiers=tiers,
            monitor=monitor,
            promote_on_read=False,
            write_low_first=True,
            store_id=store_id,
        )
        self._enable_debug = enable_debug

    def __setitem__(self, key, value) -> None:
        if self._enable_debug and is_rank_zero():
            super().__setitem__(key, value)


class LocalTieredCacheStore(TieredCacheStore):
    """分布式场景下每个 rank 本地使用的三级缓存容器。

    数据读写全部在本地 tiers 完成（零 IPC）。可选注入 ``global_lock`` +
    ``global_memory_used`` / ``global_disk_used``（:class:`multiprocessing.Value`）：
    写入/删除/提升涉及 memory/disk 层时，按需持全局锁更新两个全局计数器，
    供其他 rank 选层时感知全局水位做跃迁决策。

    同步策略（详见设计文档 3.6.6 及第 9 章"设计约束"）：

    - 非分布式场景：三个全局对象传 ``None``，:meth:`_update_global` 直接跳过，零开销。
    - device 层（本地 NPU）不入全局账，跳过全局锁。
    - 锁顺序统一为 ``self._lock → global_lock``（按需），所有更新计数路径一致，无死锁。
    - ``global_lock`` 临界区仅 ``value += size`` 一行，持锁纳秒级。
    - ``select_tier`` 不持全局锁，读 ``mp.Value.value`` 为 64 位原子读不撕裂，仅可能
      读到稍过期水位（软超容可接受，容量为软上限）。
    """

    def __init__(
        self,
        tiers: Dict[str, StorageTier],
        monitor: CapacityMonitor,
        promote_on_read: bool = True,
        write_low_first: bool = False,
        store_id: Optional[str] = None,
        global_lock: Any = None,
        global_memory_used: Any = None,
        global_disk_used: Any = None,
    ) -> None:
        super().__init__(
            tiers=tiers,
            monitor=monitor,
            promote_on_read=promote_on_read,
            write_low_first=write_low_first,
            store_id=store_id,
        )
        self._global_lock = global_lock  # mp.Lock()，非分布式传 None
        self._global_memory_used = global_memory_used  # mp.Value('q', 0, lock=False)
        self._global_disk_used = global_disk_used  # mp.Value('q', 0, lock=False)

    def _update_global(self, tier: str, size: int, sign: int) -> None:
        """按需更新全局计数器。

        非分布式（``global_lock is None``）或 device 层直接跳过；
        其余在已持有的 ``self._lock`` 内按需取 ``global_lock`` 更新对应计数器。
        """
        if self._global_lock is None or tier == DEVICE_TIER:
            return
        with self._global_lock:
            if tier == MEMORY_TIER:
                self._global_memory_used.value += sign * size
            elif tier == DISK_TIER:
                self._global_disk_used.value += sign * size

    def __setitem__(self, key, value) -> None:
        _validate_namespace_value(value, allow_npu_tensor=True)
        size = self._monitor.sizeof(value)
        is_tensor = self._monitor.is_tensor(value)
        with self._lock:
            tier = self._monitor.select_tier_with_policy(value, size, self._write_low_first)
            self._evict_existing(key)
            self._tiers[tier].put(self._internal_key(key), value)
            self._monitor.acquire(tier, size)
            self._index[key] = (tier, size, is_tensor)
            self._update_global(tier, size, +1)

    def __delitem__(self, key) -> None:
        with self._lock:
            if key not in self._index:
                raise KeyError(key)
            tier_name, size, _ = self._index.pop(key)
            self._tiers[tier_name].delete(self._internal_key(key))
            self._monitor.release(tier_name, size)
            self._update_global(tier_name, size, -1)

    def _evict_existing(self, key: str) -> None:
        if key not in self._index:
            return
        tier_name, size, _ = self._index.pop(key)
        if self._tiers[tier_name].contains(self._internal_key(key)):
            self._tiers[tier_name].delete(self._internal_key(key))
        self._monitor.release(tier_name, size)
        self._update_global(tier_name, size, -1)

    def _try_promote(self, key: str, value: Any, cur_tier: str, size: int, is_tensor: bool) -> None:
        target = self._monitor.best_available_tier(is_tensor, size)
        if not target or target == cur_tier:
            return
        # device 仅允许张量；非张量不能提升到 device
        if target == DEVICE_TIER and not is_tensor:
            return
        old_internal = self._internal_key(key)
        # 先写后删：put 失败时旧数据仍在原层，仅放弃本次提升（提升是读时优化，不应破坏语义）
        try:
            self._tiers[target].put(old_internal, value)
        except Exception as exc:
            logger.warning(
                "promote key=%s from %s to %s failed, keep in %s: %s",
                key,
                cur_tier,
                target,
                cur_tier,
                exc,
            )
            return
        self._monitor.acquire(target, size)
        self._update_global(target, size, +1)
        self._index[key] = (target, size, is_tensor)
        # delete 成功才 release + 全局 -1：失败时残留副本仍占旧层空间，保留账目避免漏减导致超容
        try:
            self._tiers[cur_tier].delete(old_internal)
            self._monitor.release(cur_tier, size)
            self._update_global(cur_tier, size, -1)
        except Exception as exc:
            logger.warning(
                "promote key=%s: delete stale copy in %s failed: %s",
                key,
                cur_tier,
                exc,
            )
