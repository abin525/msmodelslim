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
from unittest.mock import MagicMock, patch

import pytest

from msmodelslim.core.context.shared_dict_context.context import SharedDictContext, SharedNamespace


@pytest.mark.skipif(sys.platform != "linux", reason="SharedDictContext requires Linux (PeercredManager)")
class TestSharedDictContext:
    """Tests for SharedDictContext namespace (single-process, patterns from test_shared_context)."""

    @pytest.fixture
    def shared_ctx(self):
        ctx = SharedDictContext(enable_debug=True)
        yield ctx
        ctx._manager.shutdown()

    def test_getitem_creates_namespace_when_key_missing(self, shared_ctx):
        """场景：首次访问 namespace key。预期：创建并可写入 state。"""
        ns = shared_ctx["test"]
        ns.state["string"] = "hello"
        ns.state["int"] = 42
        assert shared_ctx["test"].state["string"] == "hello"
        assert shared_ctx["test"].state["int"] == 42

    def test_namespace_accepts_whitelist_types_when_written(self, shared_ctx):
        """场景：写入白名单类型到 state。预期：读写一致。"""
        torch = pytest.importorskip("torch")
        ns = shared_ctx["types"]
        t = torch.tensor([1.0, 2.0], device="cpu")
        ns.state["tensor"] = t
        ns.state["list"] = [1, "two"]
        assert torch.allclose(ns.state["tensor"], t)
        assert ns.state["list"] == [1, "two"]


class TestSharedDictContextMocked:
    """Tests for SharedDictContext with mocked PeercredManager (all platforms)."""

    def test_getitem_creates_namespace_when_key_missing(self):
        """场景：mock manager 下首次访问 key。预期：创建 SharedNamespace。"""
        mock_mgr = MagicMock()
        mock_mgr.dict.return_value = {}
        mock_mgr.validated_dict = MagicMock(return_value=MagicMock())

        ctx = SharedDictContext.__new__(SharedDictContext)
        ctx._enable_debug = False
        ctx._manager = mock_mgr
        ctx._address = "/tmp/fake.sock"
        ctx._namespaces = {}

        ns = ctx["ns1"]
        assert isinstance(ns, SharedNamespace)
        assert "ns1" in ctx._namespaces

    def test_getstate_clears_manager_when_pickled(self):
        """场景：__getstate__。预期：_manager 置 None。"""
        ctx = SharedDictContext.__new__(SharedDictContext)
        ctx._manager = MagicMock()
        ctx._address = "/tmp/x.sock"
        ctx._namespaces = {}
        ctx._enable_debug = True
        state = ctx.__getstate__()
        assert state["_manager"] is None

    def test_ensure_manager_reconnects_when_manager_none(self):
        """场景：_manager 为 None 时 _ensure_manager。预期：重建 PeercredManager。"""
        ctx = SharedDictContext.__new__(SharedDictContext)
        ctx._manager = None
        ctx._address = "/tmp/recon.sock"
        with patch("msmodelslim.core.context.shared_dict_context.context.PeercredManager") as mock_cls:
            mock_cls.return_value = MagicMock()
            mgr = ctx._ensure_manager()
            mock_cls.assert_called_once_with(address="/tmp/recon.sock")
            assert mgr is mock_cls.return_value

    def test_repr_shows_context_type_when_called(self):
        """场景：SharedDictContext.__repr__。预期：含 SharedContext。"""
        ctx = SharedDictContext.__new__(SharedDictContext)
        ctx._namespaces = MagicMock()
        ctx._namespaces.keys.return_value = ["a"]
        assert "SharedContext" in repr(ctx)

    def test_setstate_restores_fields_when_unpickled(self):
        """场景：__setstate__。预期：_manager 为 None 且保留 enable_debug。"""
        ctx = SharedDictContext.__new__(SharedDictContext)
        ctx.__setstate__({"_enable_debug": True, "_address": "/tmp/x", "_namespaces": {}})
        assert ctx._manager is None
        assert ctx._enable_debug is True
