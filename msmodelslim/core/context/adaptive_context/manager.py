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

adaptive_context.manager
========================

分布式自适应上下文的多进程管理器，复用
:mod:`msmodelslim.core.context.shared_dict_context.peercred_manager` 已验证的
Peercred IPC 基础设施（SO_PEERCRED 鉴权 + 抽象命名空间 socket + 方法白名单 +
pickle 前后校验）。

设计要点：
- 服务端进程自建三级后端与容量监测（不可 pickle，必须在 server 侧构建）。
- 客户端经 ``PeercredProxy`` 远程访问 ``tiered_cache`` 容器，IPC 层零改动。
- 容量协调全局化：所有 client 共享 server 侧同一组 tiers/monitor。
"""

import threading
from typing import Any, Dict, Optional

from msmodelslim.core.context.interface import IValidatedState
from msmodelslim.core.context.shared_dict_context.peercred_manager import (
    PeercredManager,
    PeercredServer,
    PeercredProxy,
    _container_registry,
    _run_server_process,
)
from msmodelslim.utils.logging import get_logger

from .cache_store import TieredCacheStore, DebugTieredStore
from .capacity_monitor import CapacityMonitor
from .config_loader import AdaptiveConfig
from .storage_tier import StorageTier

logger = get_logger("msmodelslim.core.context.adaptive_context")

TIERED_CACHE_TYPE = "tiered_cache"


class PeercredTieredCacheStore(IValidatedState):
    """服务端容器：持有真实 :class:`TieredCacheStore` + 线程锁。

    所有方法在 ``threading.Lock`` 保护下转发到内部 store，保证多 client 并发安全。
    与 :class:`PeercredValidatedDict` 同构。
    """

    def __init__(
        self,
        tiers: Dict[str, StorageTier],
        monitor: CapacityMonitor,
        promote_on_read: bool = True,
        write_low_first: bool = False,
        enable_debug: bool = False,
    ) -> None:
        if enable_debug or write_low_first:
            self._store = DebugTieredStore(
                tiers=tiers,
                monitor=monitor,
                enable_debug=enable_debug,
            )
        else:
            self._store = TieredCacheStore(
                tiers=tiers,
                monitor=monitor,
                promote_on_read=promote_on_read,
                write_low_first=write_low_first,
            )
        self._lock = threading.Lock()

    def __getitem__(self, key):
        with self._lock:
            return self._store[key]

    def __setitem__(self, key, value) -> None:
        with self._lock:
            self._store[key] = value

    def __delitem__(self, key) -> None:
        with self._lock:
            del self._store[key]

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._store

    def __iter__(self):
        with self._lock:
            return iter(list(self._store))

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def __repr__(self) -> str:
        with self._lock:
            return repr(self._store)

    def keys(self):
        with self._lock:
            return list(self._store.keys())

    def values(self):
        with self._lock:
            return [self._store[k] for k in list(self._store)]

    def items(self):
        with self._lock:
            return [(k, self._store[k]) for k in list(self._store)]

    def get(self, key, default=None):
        with self._lock:
            if key in self._store:
                return self._store[key]
            return default

    def pop(self, key, *args):
        with self._lock:
            if key in self._store:
                value = self._store[key]
                del self._store[key]
                return value
            if args:
                return args[0]
            raise KeyError(key)

    def clear(self):
        with self._lock:
            for key in list(self._store):
                del self._store[key]

    def update(self, other=(), **kwargs):
        with self._lock:
            if hasattr(other, "items"):
                other = other.items()
            for key, value in other:
                self._store[key] = value
            for key, value in kwargs.items():
                self._store[key] = value

    def setdefault(self, key, default=None):
        with self._lock:
            if key in self._store:
                return self._store[key]
            self._store[key] = default
            return default


_container_registry[TIERED_CACHE_TYPE] = PeercredTieredCacheStore


class AdaptivePeercredServer(PeercredServer):
    """自适应上下文服务端：维持跨进程 dict 能力 + 统计变量容器。

    server 端不持有三级后端（device/memory/disk 均在各 rank 本地）；
    仅提供：
    - 存量 ``PeercredSharedDict`` 能力（跨进程数据交换）；
    - ``shared_stats`` 容器：各 rank 写入/删除后同步本 rank 用量，供全局水位协调。
    详见设计文档 3.6.6 及第 9 章"设计约束"。
    """

    def __init__(self, address, allowed_uids, config: AdaptiveConfig, save_path: Optional[str]):
        super().__init__(address, allowed_uids)
        self._adaptive_config = config
        self._save_path = save_path

    def _handle_create_dict(self, conn, request: Dict):
        """重写：支持 ``tiered_cache`` 自定义容器类型。

        ``tiered_cache`` 映射为存量 ``PeercredSharedDict``（普通共享 dict），
        用于跨进程数据交换（memory/disk 在本地，此容器仅做显式共享）。

        统计变量不再走 server dict：改用共享内存
        （``multiprocessing.Lock`` + ``multiprocessing.Value``，主进程创建后 pickle 下发），
        由 :class:`LocalTieredCacheStore._update_global` 按需同步，零 socket IPC。
        """
        obj_type = request.get("obj_type", "dict")
        if obj_type == TIERED_CACHE_TYPE:
            obj_id = request.get("obj_id")
            with self._lock:
                self.registry[(obj_type, obj_id)] = {}
            conn.send(None)
            return
        super()._handle_create_dict(conn, request)


def _run_adaptive_server_process(address, allowed_uids, config, save_path):
    """服务端进程入口：构建自适应 server 并服务。"""
    server = AdaptivePeercredServer(address, allowed_uids, config, save_path)
    server.serve_forever()


class AdaptiveManager(PeercredManager):
    """自适应上下文管理器，复用 PeercredManager 的进程管理/抽象命名空间 socket。

    server 进程仅维持 dict 能力 + 统计变量容器（不持有三级后端）；
    client 通过 :meth:`shared_stats` 获取统计变量 proxy 做全局水位协调，
    通过 :meth:`tiered_cache` 获取跨进程共享 dict 容器。
    """

    def __init__(self, config: AdaptiveConfig, save_path: Optional[str] = None,
                 address: Optional[str] = None, allowed_uids=None):
        super().__init__(address=address, allowed_uids=allowed_uids)
        self._adaptive_config = config
        self._save_path = save_path

    def start(self):
        if self._is_client:
            # client 模式：不启动 server，直接返回（server 已在主进程启动）
            return
        from multiprocessing import Process
        self._process = Process(
            target=_run_adaptive_server_process,
            args=(self.address, self.allowed_uids, self._adaptive_config, self._save_path),
        )
        self._process.start()
        import time
        from msmodelslim.core.context.shared_dict_context.peercred_manager import (
            SERVER_STARTUP_DELAY,
            SERVER_SOCKET_WAIT_TIMEOUT,
            EnvError,
            _try_connect_unix,
            format_address_for_log,
            util,
        )
        time.sleep(SERVER_STARTUP_DELAY)
        deadline = time.monotonic() + SERVER_SOCKET_WAIT_TIMEOUT
        while time.monotonic() < deadline:
            if _try_connect_unix(self.address, timeout=1.0):
                break
            time.sleep(0.05)
        else:
            PeercredManager._finalize_manager(self._process)
            raise EnvError(
                "Adaptive server socket did not become ready at %s within %ss"
                % (format_address_for_log(self.address), SERVER_SOCKET_WAIT_TIMEOUT),
                action="Please ensure the adaptive server process can start and bind its abstract socket.",
            )
        logger.debug("AdaptiveManager started at %s", format_address_for_log(self.address))
        util.Finalize(self, PeercredManager._finalize_manager, args=(self._process,), exitpriority=0)

    def tiered_cache(
        self,
        promote_on_read: bool = True,
        write_low_first: bool = False,
        enable_debug: bool = False,
    ) -> PeercredProxy:
        """创建远程 ``tiered_cache`` 共享 dict 容器，返回 :class:`PeercredProxy`。"""
        return self._create_object(
            TIERED_CACHE_TYPE,
            promote_on_read=promote_on_read,
            write_low_first=write_low_first,
            enable_debug=enable_debug,
        )
