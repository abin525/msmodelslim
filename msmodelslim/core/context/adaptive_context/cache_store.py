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

import os
import uuid
import threading
from typing import Any, Dict, Optional

import torch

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
        tier = self._monitor.select_tier_with_policy(value, size, self._write_low_first)
        with self._lock:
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
        self._tiers[cur_tier].delete(old_internal)
        self._monitor.release(cur_tier, size)
        self._tiers[target].put(old_internal, value)
        self._monitor.acquire(target, size)
        self._index[key] = (target, size, is_tensor)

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
        return "%s(store_id=%s, keys=%d)" % (
            self.__class__.__name__, self._store_id, len(self._index)
        )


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


class DistributedTieredCacheStore(IValidatedState):
    """分布式客户端混合调度器：本地 device + 远程 memory/disk。

    device 层在每个 rank 进程本地构建并绑定各自 NPU 卡（零 IPC 命中）；
    memory/disk 经 :class:`PeercredProxy` 远程访问 server 侧共享后端。
    详见设计文档 3.6.6 多卡分布式架构。

    Args:
        local_device: 本 rank 的 :class:`DeviceStorage`（绑本卡 NPU）。
        remote_store: 指向 server 侧 ``PeercredTieredCacheStore`` 的
            :class:`PeercredProxy`（server 的 device 容量为 0，仅管 memory/disk）。
        promote_on_read: 读时是否从远程提升回本地 device（state=True, debug=False）。
        write_low_first: 写入是否优先低级层（debug=True → 直接写远程 disk）。
        store_id: 键空间隔离标识；留空则自动生成。
    """

    def __init__(
        self,
        local_device: StorageTier,
        remote_store: IValidatedState,
        promote_on_read: bool = True,
        write_low_first: bool = False,
        store_id: Optional[str] = None,
    ) -> None:
        self._local_device = local_device
        self._remote = remote_store
        self._promote_on_read = promote_on_read
        self._write_low_first = write_low_first
        self._store_id = store_id or uuid.uuid4().hex
        # _index[key] = (location, size, is_tensor)  location: "local" | "remote"
        self._index: Dict[str, tuple] = {}
        self._lock = threading.RLock()

    def _internal_key(self, key: str) -> str:
        return "%s::%s" % (self._store_id, key)

    def __setitem__(self, key, value) -> None:
        _validate_namespace_value(value, allow_npu_tensor=True)
        size = CapacityMonitor.sizeof(value)
        is_tensor = CapacityMonitor.is_tensor(value)
        with self._lock:
            self._evict_existing(key)
            # debug 场景（write_low_first=True）直接写远程低层，不经本地 device
            if not self._write_low_first and is_tensor \
                    and self._local_device.remaining() >= size:
                self._local_device.put(self._internal_key(key), value)
                self._index[key] = ("local", size, True)
            else:
                # tensor 放不下本地 device，或非 tensor → 下放到 server memory/disk
                self._remote[key] = value
                self._index[key] = ("remote", size, is_tensor)

    def __getitem__(self, key):
        with self._lock:
            if key not in self._index:
                raise KeyError(key)
            location, size, is_tensor = self._index[key]
            if location == "local":
                return self._local_device.get(self._internal_key(key))
            value = self._remote[key]
            if self._promote_on_read and is_tensor:
                self._try_promote(key, value, size)
            return value

    def __delitem__(self, key) -> None:
        with self._lock:
            if key not in self._index:
                raise KeyError(key)
            location, _, _ = self._index.pop(key)
            if location == "local":
                self._local_device.delete(self._internal_key(key))
            else:
                del self._remote[key]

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
        location, _, _ = self._index.pop(key)
        ik = self._internal_key(key)
        if location == "local":
            if self._local_device.contains(ik):
                self._local_device.delete(ik)
        else:
            try:
                del self._remote[key]
            except KeyError:
                pass

    def _try_promote(self, key: str, value: Any, size: int) -> None:
        """从远程 memory/disk 提升回本地 device。"""
        if self._local_device.remaining() >= size:
            ik = self._internal_key(key)
            self._local_device.put(ik, value)
            try:
                del self._remote[key]
            except KeyError:
                pass
            self._index[key] = ("local", size, True)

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
        return "%s(store_id=%s, keys=%d)" % (
            self.__class__.__name__, self._store_id, len(self._index)
        )
