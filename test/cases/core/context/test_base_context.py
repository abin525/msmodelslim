#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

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

import pytest
from collections.abc import MutableMapping

from msmodelslim.core.context.context_factory import ContextFactory
from msmodelslim.core.context.base import ContextManager, get_current_context
from msmodelslim.utils.exception import SchemaValidateError


class CustomInvalidType:
    """Custom class used to validate non-whitelist type rejection."""

    def __init__(self, name: str = "invalid") -> None:
        self.name = name


def test_context_factory_single_process():
    """Test local context factory for single-process scenarios."""
    factory = ContextFactory()
    ctx = factory.create(is_distributed=False)
    with ContextManager(ctx=ctx):
        ctx_obj = get_current_context()
        ctx_obj.create_namespace("Quarot")
        assert isinstance(ctx_obj["Quarot"].state, MutableMapping)
        assert isinstance(ctx_obj["Quarot"].debug, MutableMapping)
        ctx_obj["Quarot"].state["foo"] = "bar"
        ctx_obj["Quarot"].debug["baz"] = 1
        assert ctx_obj["Quarot"].state["foo"] == "bar"
        assert ctx_obj["Quarot"].debug["baz"] == 1


def test_shared_namespace_state_rejects_non_whitelist_custom_type():
    """Test state rejects non-whitelist custom class instances."""
    factory = ContextFactory()
    ctx = factory.create(is_distributed=False)

    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        with pytest.raises(SchemaValidateError, match="Unsupported value type"):
            ns.state["invalid"] = CustomInvalidType("state")


def test_shared_namespace_debug_rejects_non_whitelist_custom_type():
    """Test debug rejects non-whitelist custom class instances."""
    factory = ContextFactory()
    ctx = factory.create(is_distributed=False)

    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        with pytest.raises(SchemaValidateError, match="Unsupported value type"):
            ns.debug["invalid"] = CustomInvalidType("debug")
