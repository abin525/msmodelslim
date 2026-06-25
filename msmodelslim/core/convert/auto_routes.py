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

Global optimal IR routes for ``route: auto``.

扩展新路径请调用 ``core.convert.extend.register_auto_route``，无需修改本文件。
"""

from __future__ import annotations

from msmodelslim.core.convert.extend import resolve_auto_route as _resolve_auto_route
from msmodelslim.core.convert.types import IRKind

__all__ = ["resolve_auto_route"]


def resolve_auto_route(src_ir: IRKind, dst_ir: IRKind) -> list[IRKind]:
    """Look up the optimal route for (src_ir, dst_ir); raise if unsupported."""
    return _resolve_auto_route(src_ir, dst_ir)
