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
- 服务端进程仅维持跨进程 dict 容器（不持有三级后端、不碰 NPU），fork 安全。
- 客户端经 ``PeercredProxy`` 远程访问 ``tiered_cache`` 容器做显式跨进程数据交换。
- 统计变量走共享内存（``mp.Lock`` + ``mp.Value``），不走 server；数据读写在各 rank 本地完成（零 IPC）。
"""

from typing import Dict, Optional

from msmodelslim.core.context.shared_dict_context.peercred_manager import (
    PeercredManager,
    PeercredServer,
    PeercredProxy,
    _run_server_process,
)
from msmodelslim.utils.logging import get_logger

from .config_loader import AdaptiveConfig

logger = get_logger("msmodelslim.core.context.adaptive_context")

TIERED_CACHE_TYPE = "tiered_cache"


class AdaptivePeercredServer(PeercredServer):
    """自适应上下文服务端：仅维持跨进程 dict 能力。

    server 端不持有三级后端（device/memory/disk 均在各 rank 本地）；
    仅提供存量 ``PeercredSharedDict`` 能力（跨进程数据交换）。
    统计变量走共享内存（``mp.Lock`` + ``mp.Value``），不在 server。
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

        统计变量不走 server dict：改用共享内存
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

    server 进程仅维持 dict 能力（不持有三级后端、不碰 NPU）；
    client 通过 :meth:`tiered_cache` 获取跨进程共享 dict 容器做显式数据交换。
    统计变量走共享内存（主进程创建 ``mp.Lock`` + ``mp.Value``，pickle 下发各 rank）。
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

    def tiered_cache(self) -> PeercredProxy:
        """创建远程 ``tiered_cache`` 共享 dict 容器，返回 :class:`PeercredProxy`。

        用于显式跨进程数据交换（默认数据存各 rank 本地，不自动共享）。
        """
        return self._create_object(TIERED_CACHE_TYPE)
