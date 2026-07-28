#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Data-free IR transform processors for offline convert.

Lazy-export ``register_convert_processors`` to avoid circular imports when
submodules (e.g. ``mxfp4_ct_to_float``) are imported during ``mp.spawn`` unpickle.
"""

from __future__ import annotations

from typing import Any

from msmodelslim.processor.convert.base import BaseConvertProcessor

__all__ = ["BaseConvertProcessor", "register_convert_processors"]


def __getattr__(name: str) -> Any:
    if name == "register_convert_processors":
        from msmodelslim.processor.convert.registry import register_convert_processors

        return register_convert_processors
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
