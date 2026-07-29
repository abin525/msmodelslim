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

adaptive_context.context
========================

本地 :class:`AdaptiveContext` 与分布式 :class:`AdaptiveSharedContext`，以及工厂
:class:`AdaptiveContextFactory`。

设计要点：
- 三级后端在 context 层构建一次，所有 namespace 共享（全局容量）。
- namespace 间键空间通过 ``TieredCacheStore.store_id`` 隔离。
- 分布式上下文复用 :class:`AdaptiveManager`（Peercred IPC）。
"""

from typing import Any, List, Optional

from msmodelslim.core.context.base import BaseContext
from msmodelslim.core.context.interface import IContext, IContextFactory, INamespace

from .capacity_monitor import CapacityMonitor, DEVICE_TIER, MEMORY_TIER, DISK_TIER
from .config_loader import AdaptiveConfig, load_adaptive_config
from .namespace import AdaptiveNamespace
from .storage_tier import DeviceStorage, MemoryStorage, DiskStorage
from .cache_store import LocalTieredCacheStore, DebugTieredStore
from msmodelslim.utils.logging import get_logger

logger = get_logger("msmodelslim.core.context.adaptive_context")


def build_tiers(config: AdaptiveConfig, save_path: Optional[str] = None, device: Optional[str] = None) -> dict:
    """根据配置构建三级 ``StorageTier``。

    Args:
        config: 自适应配置。
        save_path: 落盘根目录。
        device: 显式指定 NPU 设备号（分布式场景按 rank 绑卡）；留空取配置默认。
    """
    device_tier = DeviceStorage(
        capacity_limit=config.device_capacity_limit,
        device=device or config.resolve_npu_device(),
    )
    memory = MemoryStorage(capacity_limit=config.memory_capacity_limit)
    disk = DiskStorage(
        capacity_limit=config.disk_capacity_limit,
        root_dir=config.resolve_disk_dir(save_path),
    )
    return {DEVICE_TIER: device_tier, MEMORY_TIER: memory, DISK_TIER: disk}


class AdaptiveContext(BaseContext):
    """单进程自适应上下文。

    三级后端与容量监测在构造时建立一次，所有 namespace 共享。
    """

    def __init__(
        self,
        enable_debug: bool = False,
        config: Optional[AdaptiveConfig] = None,
        save_path: Optional[str] = None,
    ) -> None:
        super().__init__(enable_debug=enable_debug)
        self._config = config or load_adaptive_config()
        self._save_path = save_path
        self._tiers = build_tiers(self._config, save_path)
        self._monitor = CapacityMonitor(self._tiers)

    def _make_namespace(self) -> AdaptiveNamespace:
        return AdaptiveNamespace(
            enable_debug=self._enable_debug,
            tiers=self._tiers,
            monitor=self._monitor,
            state_promote_on_read=self._config.state_promote_on_read,
        )

    def __getitem__(self, key: str) -> INamespace:
        if key not in self._namespaces:
            self._namespaces[key] = self._make_namespace()
        return self._namespaces[key]

    def __repr__(self) -> str:
        return "%s(namespaces=%s)" % (self.__class__.__name__, list(self._namespaces.keys()))


class AdaptiveContextFactory(IContextFactory):
    """自适应上下文工厂。

    Args:
        enable_debug: 是否开启 debug 记录。
        context_type: 上下文类型，``"default"`` 走存量逻辑，``"adaptive"`` 走本组件。
        config: 自适应配置；留空则从 ``config.ini`` 加载。
        save_path: 量化权重保存路径，用于推断硬盘缓存根目录。
    """

    def __init__(
        self,
        enable_debug: bool = False,
        context_type: str = "default",
        config: Optional[AdaptiveConfig] = None,
        save_path: Optional[str] = None,
    ) -> None:
        self.enable_debug = enable_debug
        self.context_type = context_type
        self.config = config
        self.save_path = save_path

    def create(self, is_distributed: bool = False) -> IContext:
        if self.context_type != "adaptive":
            raise ValueError(
                "AdaptiveContextFactory only supports context_type='adaptive', "
                "got %r. Use ContextFactory for 'default'." % self.context_type
            )
        if is_distributed:
            return AdaptiveSharedContext(
                enable_debug=self.enable_debug,
                config=self.config,
                save_path=self.save_path,
            )
        return AdaptiveContext(
            enable_debug=self.enable_debug,
            config=self.config,
            save_path=self.save_path,
        )


class AdaptiveSharedContext(AdaptiveContext):
    """多进程自适应上下文，复用 :class:`AdaptiveManager`（Peercred IPC）。

    每个 rank 在本地构建完整三级后端（device 绑本 rank NPU、memory/disk 本地），
    数据读写全部在本地完成（零 IPC）；server 端仅维持跨进程 dict 能力 +
    统计变量容器，client 写入/删除后同步本 rank 用量到统计变量，供全局水位
    协调。详见设计文档 3.6.6 及第 9 章"设计约束"。
    """

    def __init__(  # pylint: disable=super-init-not-called,non-parent-init-called
        self,
        enable_debug: bool = False,
        config: Optional[AdaptiveConfig] = None,
        save_path: Optional[str] = None,
        server_address: Optional[str] = None,
        global_lock: Any = None,
        global_memory_used: Any = None,
        global_disk_used: Any = None,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        from .manager import AdaptiveManager

        BaseContext.__init__(self, enable_debug=enable_debug)
        self._config = config or load_adaptive_config()
        self._save_path = save_path
        # server_address 传入 → client 模式（连接已有 server，不 fork，避免 NPU+fork 冲突）
        # server_address 不传 → server 模式（fork server，需在 NPU 初始化前调用）
        self._manager = AdaptiveManager(self._config, save_path, address=server_address)
        self._manager.start()
        # 全局统计变量（mp.Lock + 2 个 mp.Value，主进程创建，pickle 下发子进程）。
        # 非分布式场景传 None，LocalTieredCacheStore._update_global 直接跳过，零开销。
        self._global_lock = global_lock
        self._global_memory_used = global_memory_used
        self._global_disk_used = global_disk_used
        # 非连续卡映射（如屏蔽故障卡用 [0,2,3]）：rank i 实际用 device_indices[i] 号卡。
        # 不传时退回 rank i ↔ npu:i 的连续假设（既有行为）。
        self._device_indices = device_indices
        # 本地完整三级后端（device 绑本 rank 的 NPU）
        self._tiers = build_tiers(self._config, save_path, device=self._resolve_local_npu_device())
        self._monitor = CapacityMonitor(
            self._tiers,
            global_memory_used=global_memory_used,
            global_disk_used=global_disk_used,
        )

    @property
    def server_address(self) -> str:
        """返回 server 的 socket 地址（主进程创建后传给子进程做 client 连接）。"""
        return self._manager.address

    def _resolve_local_npu_device(self) -> str:
        """返回本 rank 的 NPU 设备号。

        分布式初始化后：
        - 传了 device_indices（如 [0,2,3]）→ 用 device_indices[rank] 取实际卡
          （支持非连续映射，可屏蔽故障卡）
        - 未传 → 退回 rank i ↔ npu:i 的连续假设（既有行为）
        否则取配置默认。
        """
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                rank = dist.get_rank()
                if self._device_indices is not None and rank < len(self._device_indices):
                    return "npu:%d" % self._device_indices[rank]
                return "npu:%d" % rank
        except Exception:  # pylint: disable=broad-except
            logger.debug("resolve local npu device failed, fallback to config default", exc_info=True)
        return self._config.resolve_npu_device()

    def _make_namespace(self) -> AdaptiveNamespace:
        state_store = LocalTieredCacheStore(
            tiers=self._tiers,
            monitor=self._monitor,
            promote_on_read=self._config.state_promote_on_read,
            write_low_first=False,
            global_lock=self._global_lock,
            global_memory_used=self._global_memory_used,
            global_disk_used=self._global_disk_used,
        )
        debug_store = DebugTieredStore(
            tiers=self._tiers,
            monitor=self._monitor,
            enable_debug=self._enable_debug,
        )
        return AdaptiveNamespace(
            enable_debug=self._enable_debug,
            tiers=self._tiers,
            monitor=self._monitor,
            state_promote_on_read=self._config.state_promote_on_read,
            state_factory=lambda: state_store,
            debug_factory=lambda: debug_store,
        )

    def shutdown(self) -> None:
        if hasattr(self, "_manager") and self._manager is not None:
            self._manager.shutdown()

    def __getstate__(self):
        """pickle 支持：排除不可序列化的 _manager/_tiers，子进程重建。

        照搬 SharedDictContext 模式：保存 server address，
        子进程 __setstate__ 后用 address 重连 manager（client 模式）+ 重建 _tiers。
        """
        state = self.__dict__.copy()
        state["_server_address"] = self._manager.address if self._manager else None
        state["_manager"] = None
        state["_tiers"] = None
        state["_monitor"] = None
        state["_namespaces"] = {}
        return state

    def __setstate__(self, state):
        """子进程反序列化：用 address 重连 manager + 重建本地 _tiers。"""
        self.__dict__.update(state)
        from .manager import AdaptiveManager

        addr = getattr(self, "_server_address", None)
        self._manager = AdaptiveManager(self._config, self._save_path, address=addr)
        self._manager.start()  # client 模式：连接已有 server，不 fork
        self._tiers = build_tiers(self._config, self._save_path, device=self._resolve_local_npu_device())
        self._monitor = CapacityMonitor(
            self._tiers,
            global_memory_used=self._global_memory_used,
            global_disk_used=self._global_disk_used,
        )

    def __del__(self):
        try:
            self.shutdown()
        except Exception:  # nosec B110 - 析构期吞异常避免抛出
            pass
