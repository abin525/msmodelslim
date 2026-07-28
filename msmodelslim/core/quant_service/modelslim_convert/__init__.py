#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
modelslim_convert quant_service：离线权重格式转换（data-free，不经 runner 校准）。

Keep this package ``__init__`` lazy: eager imports of ``quant_service`` create a
circular import with ``processor.convert.registry`` under ``mp.spawn`` unpickle
(Kimi-K3 adapter → convert_mxfp4 → convert.registry → modelslim_convert → …).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ModelslimConvertQuantService",
    "ModelslimConvertQuantServiceConfig",
    "ModelslimConvertQuantConfig",
]


def __getattr__(name: str) -> Any:
    if name == "ModelslimConvertQuantConfig":
        from .quant_config import ModelslimConvertQuantConfig

        return ModelslimConvertQuantConfig
    if name == "ModelslimConvertQuantService":
        from .quant_service import ModelslimConvertQuantService

        return ModelslimConvertQuantService
    if name == "ModelslimConvertQuantServiceConfig":
        from .quant_service import ModelslimConvertQuantServiceConfig

        return ModelslimConvertQuantServiceConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
