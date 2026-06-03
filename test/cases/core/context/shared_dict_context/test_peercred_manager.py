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
"""

import sys

import pytest

from msmodelslim.utils.exception import UnsupportedError


@pytest.mark.skipif(sys.platform != "linux", reason="SO_PEERCRED requires Linux")
class TestPeercredManager:
    """Tests for PeercredManager on Linux."""

    def test_start_creates_validated_dict_proxy_when_started(self):
        """场景：PeercredManager.start 后创建 validated_dict。预期：可读写代理 dict。"""
        from msmodelslim.core.context.shared_dict_context.peercred_manager import PeercredManager

        manager = PeercredManager()
        try:
            manager.start()
            proxy = manager.validated_dict()
            proxy["key"] = "value"
            assert proxy["key"] == "value"
        finally:
            manager.shutdown()

    def test_get_peer_credentials_returns_pid_uid_gid_when_local_socket(self):
        """场景：本地 Unix socket 连接。预期：get_peer_credentials 返回三元组。"""
        import os
        import socket
        import tempfile

        from msmodelslim.core.context.shared_dict_context.peercred_manager import (
            PeercredListener,
            get_peer_credentials,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            addr = os.path.join(tmpdir, "test.sock")
            listener = PeercredListener(addr)
            listener.start()
            try:
                client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # pylint: disable=no-member
                client.connect(addr)
                server_conn, _ = listener.accept()
                pid, uid, gid = get_peer_credentials(server_conn)
                assert pid > 0
                assert uid == os.getuid()  # pylint: disable=no-member
                assert gid == os.getgid()  # pylint: disable=no-member
                server_conn.close()
                client.close()
            finally:
                listener.close()


@pytest.mark.skipif(sys.platform == "linux", reason="Only run platform guard test off Linux")
class TestPeercredPlatformCheck:
    """Tests for platform guard on non-Linux."""

    def test_check_platform_support_raises_unsupported_error_when_not_linux(self):
        """场景：非 Linux 调用 _check_platform_support。预期：UnsupportedError。"""
        from msmodelslim.core.context.shared_dict_context import peercred_manager as pm

        pm._platform_checked = False
        try:
            with pytest.raises(UnsupportedError, match="not supported"):
                pm._check_platform_support()
        finally:
            pm._platform_checked = False
