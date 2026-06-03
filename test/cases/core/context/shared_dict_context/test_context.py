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

from msmodelslim.core.context.shared_dict_context.context import SharedDictContext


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
