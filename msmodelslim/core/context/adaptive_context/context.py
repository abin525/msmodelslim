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

from typing import Optional

from msmodelslim.core.context.base import BaseContext
from msmodelslim.core.context.interface import IContext, IContextFactory, INamespace

from .capacity_monitor import CapacityMonitor, DEVICE_TIER, MEMORY_TIER, DISK_TIER
from .config_loader import AdaptiveConfig, load_adaptive_config
from .namespace import AdaptiveNamespace
from .storage_tier import DeviceStorage, MemoryStorage, DiskStorage, StorageTier
from .cache_store import DistributedTieredCacheStore
from msmodelslim.utils.logging import get_logger

logger = get_logger("msmodelslim.core.context.adaptive_context")


def build_tiers(config: AdaptiveConfig, save_path: Optional[str] = None) -> dict:
    """根据配置构建三级 ``StorageTier``。"""
    device = DeviceStorage(
        capacity_limit=config.device_capacity_limit,
        device=config.resolve_npu_device(),
    )
    memory = MemoryStorage(capacity_limit=config.memory_capacity_limit)
    disk = DiskStorage(
        capacity_limit=config.disk_capacity_limit,
        root_dir=config.resolve_disk_dir(save_path),
    )
    return {DEVICE_TIER: device, MEMORY_TIER: memory, DISK_TIER: disk}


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
        return "%s(namespaces=%s)" % (
            self.__class__.__name__, list(self._namespaces.keys())
        )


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
            from .manager import AdaptiveSharedContext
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

    device 层在每个 rank 进程本地构建并绑定各自 NPU 卡（零 IPC 命中）；
    memory/disk 经 ``PeercredProxy`` 远程访问 server 侧共享后端。
    详见设计文档 3.6.6 多卡分布式架构。
    """

    def __init__(
        self,
        enable_debug: bool = False,
        config: Optional[AdaptiveConfig] = None,
        save_path: Optional[str] = None,
    ) -> None:
        from .manager import AdaptiveManager
        BaseContext.__init__(self, enable_debug=enable_debug)
        self._config = config or load_adaptive_config()
        self._save_path = save_path
        # server 侧 memory/disk 共享后端
        self._manager = AdaptiveManager(self._config, save_path)
        self._manager.start()
        # 本地 device 层（绑本 rank 的 NPU），所有 namespace 共享
        self._local_device = DeviceStorage(
            capacity_limit=self._config.device_capacity_limit,
            device=self._resolve_local_npu_device(),
        )

    def _resolve_local_npu_device(self) -> str:
        """返回本 rank 的 NPU 设备号；分布式初始化后按 rank 取卡，否则取配置默认。"""
        try:
            import torch.distributed as dist
            if dist.is_initialized():
                return "npu:%d" % dist.get_rank()
        except Exception:  # pylint: disable=broad-except
            pass
        return self._config.resolve_npu_device()

    def _make_namespace(self) -> AdaptiveNamespace:
        remote_state = self._manager.tiered_cache(
            promote_on_read=self._config.state_promote_on_read,
            write_low_first=False,
        )
        remote_debug = self._manager.tiered_cache(
            promote_on_read=False,
            write_low_first=True,
            enable_debug=self._enable_debug,
        )
        state_store = DistributedTieredCacheStore(
            local_device=self._local_device,
            remote_store=remote_state,
            promote_on_read=self._config.state_promote_on_read,
            write_low_first=False,
        )
        debug_store = DistributedTieredCacheStore(
            local_device=self._local_device,
            remote_store=remote_debug,
            promote_on_read=False,
            write_low_first=True,
        )
        return AdaptiveNamespace(
            enable_debug=self._enable_debug,
            tiers=None,
            monitor=None,
            state_promote_on_read=self._config.state_promote_on_read,
            state_factory=lambda: state_store,
            debug_factory=lambda: debug_store,
        )

    def shutdown(self) -> None:
        if hasattr(self, "_manager") and self._manager is not None:
            self._manager.shutdown()

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass
