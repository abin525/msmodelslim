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

adaptive_context.capacity_monitor
=================================

三级容量统一记账与水位告警。

:class:`CapacityMonitor` 接收三级 :class:`StorageTier`，对外提供：

- :meth:`sizeof`：估算 value 字节数（不落盘）。
- :meth:`is_tensor`：判断 value 是否为 ``torch.Tensor``。
- :meth:`select_tier`：按容量规则决定放置层，返回 ``tier_name``；三级不足抛
  :class:`ContextCapacityError`。
- :meth:`acquire` / :meth:`release`：记录某层容量增减。
- :meth:`notify_spill`：首次下放告警（device→memory 或 memory→disk 各告警一次）。

容量管理为软上限累加：``StorageTier.used()`` 已统计真实写入字节数，
``acquire``/``release`` 仅用于补充记账（如读时提升时的中间态）。
"""

import pickle  # nosec B403 - 仅估算非张量对象大小
import threading
from typing import Any, Dict, Optional

import torch

from msmodelslim.utils.exception import ContextCapacityError
from msmodelslim.utils.logging import get_logger

logger = get_logger("msmodelslim.core.context.adaptive_context")

DEVICE_TIER = "device"
MEMORY_TIER = "memory"
DISK_TIER = "disk"


class CapacityMonitor:
    """三级容量统一记账与水位告警。

    Args:
        tiers: ``{"device": StorageTier, "memory": StorageTier, "disk": StorageTier}``。
        global_memory_used: 可选的全局 memory 用量计数器
           （:class:`multiprocessing.Value`，分布式场景注入）；用于感知全局水位。
        global_disk_used: 可选的全局 disk 用量计数器（同上）。
    """

    def __init__(self, tiers: Dict[str, Any], global_memory_used: Any = None, global_disk_used: Any = None):
        self._tiers = tiers
        self._lock = threading.Lock()
        self._warned = {DEVICE_TIER: False, MEMORY_TIER: False}
        # mp.Value('q', 0, lock=False)，非分布式传 None
        self._global_memory_used = global_memory_used
        self._global_disk_used = global_disk_used

    @staticmethod
    def is_tensor(value: Any) -> bool:
        return isinstance(value, torch.Tensor)

    @staticmethod
    def sizeof(value: Any) -> int:
        """估算 value 占用字节数（不落盘）。"""
        if isinstance(value, torch.Tensor):
            return value.nbytes
        return len(pickle.dumps(value))

    def _remaining(self, tier_name: str) -> int:
        return self._tiers[tier_name].remaining()

    def select_tier(self, value: Any, size: int) -> str:
        """按容量规则决定放置层。

        - 非张量：仅可在 memory→disk 间流转。
        - 张量（state 场景，write_low_first=False）：device→memory→disk 优先高级层。
        - 张量（debug 场景，write_low_first=True）：disk→memory 优先低级层。

        三级均不足时抛 :class:`ContextCapacityError`。
        """
        is_tensor = self.is_tensor(value)
        if not is_tensor:
            return self._select_non_tensor(size)
        return self._select_tensor(size)

    def select_tier_with_policy(self, value: Any, size: int, write_low_first: bool) -> str:
        """显式传入放置策略的放置决策。"""
        is_tensor = self.is_tensor(value)
        if not is_tensor:
            return self._select_non_tensor(size)
        return self._select_tensor(size, write_low_first=write_low_first)

    def _select_non_tensor(self, size: int) -> str:
        if self._remaining(MEMORY_TIER) >= size:
            return MEMORY_TIER
        if self._remaining(DISK_TIER) >= size:
            self.notify_spill(MEMORY_TIER)
            return DISK_TIER
        raise self._build_exhausted_error(size)

    def _select_tensor(self, size: int, write_low_first: bool = False) -> str:
        if write_low_first:
            if self._remaining(DISK_TIER) >= size:
                return DISK_TIER
            if self._remaining(MEMORY_TIER) >= size:
                return MEMORY_TIER
            raise self._build_exhausted_error(size)
        if self._remaining(DEVICE_TIER) >= size:
            return DEVICE_TIER
        if self._remaining(MEMORY_TIER) >= size:
            self.notify_spill(DEVICE_TIER)
            return MEMORY_TIER
        if self._remaining(DISK_TIER) >= size:
            self.notify_spill(MEMORY_TIER)
            return DISK_TIER
        raise self._build_exhausted_error(size)

    def _build_exhausted_error(self, size: int) -> ContextCapacityError:
        device_used = self._tiers[DEVICE_TIER].used()
        memory_used = self._tiers[MEMORY_TIER].used()
        disk_used = self._tiers[DISK_TIER].used()
        return ContextCapacityError(
            "Context capacity exhausted across all storage tiers: "
            "incoming size=%d bytes, device=%d/%d, memory=%d/%d, disk=%d/%d. "
            "Please increase capacity limits or reduce calibration data size."
            % (
                size,
                device_used,
                self._tiers[DEVICE_TIER].capacity_limit,
                memory_used,
                self._tiers[MEMORY_TIER].capacity_limit,
                disk_used,
                self._tiers[DISK_TIER].capacity_limit,
            )
        )

    def notify_spill(self, from_tier: str) -> None:
        """首次下放告警，每个层级仅告警一次。"""
        with self._lock:
            if from_tier not in self._warned or self._warned[from_tier]:
                return
            self._warned[from_tier] = True
        if from_tier == DEVICE_TIER:
            logger.warning(
                "Device memory capacity exceeded, data spilling to host memory. This may cause performance degradation."
            )
        elif from_tier == MEMORY_TIER:
            logger.warning(
                "Host memory capacity exceeded, data spilling to disk. This may cause severe performance degradation."
            )

    def acquire(self, tier_name: str, size: int) -> None:
        """记录某层容量增加。

        实际数据已由 ``StorageTier.put`` 写入，此处仅为语义完备的记账钩子。
        真实用量以 ``StorageTier.used()`` 为准。
        """

    def release(self, tier_name: str, size: int) -> None:
        """记录某层容量释放。真实用量以 ``StorageTier.used()`` 为准。"""

    def best_available_tier(self, is_tensor: bool, size: int) -> str:
        """返回能容纳该数据的最高层；若 device 不可用（非张量或容量不足）则回退。"""
        if is_tensor and self._remaining(DEVICE_TIER) >= size:
            return DEVICE_TIER
        if self._remaining(MEMORY_TIER) >= size:
            return MEMORY_TIER
        if self._remaining(DISK_TIER) >= size:
            return DISK_TIER
        return ""

    def get_global_stats(self) -> Optional[Dict[str, int]]:
        """读取全局计数器，返回 ``{"memory_used": int, "disk_used": int}``。

        分布式场景下，选层时可调用本方法感知全局水位，决定是否提前下放。
        直接读 :class:`multiprocessing.Value.value`（64 位原子读，无锁、无 socket IPC）。
        无全局变量时返回 ``None``（单进程模式）。
        """
        if self._global_memory_used is None:
            return None
        try:
            return {
                "memory_used": self._global_memory_used.value,
                "disk_used": self._global_disk_used.value,
            }
        except Exception:  # pylint: disable=broad-except
            logger.debug("get_global_stats failed (non-fatal)", exc_info=True)
            return None
