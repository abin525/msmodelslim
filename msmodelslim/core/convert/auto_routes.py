#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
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
