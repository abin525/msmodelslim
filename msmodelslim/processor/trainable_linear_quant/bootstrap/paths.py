#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Layer path conventions for qconfig lookup across TLQ phases."""

from __future__ import annotations

from typing import Iterator, Tuple

import torch
from torch import nn

SUPPORTED_LAYER_TYPES = (torch.nn.Linear,)


def iter_block_prefixed_modules(
    block: nn.Module,
    block_name: str,
) -> Iterator[Tuple[str, nn.Module]]:
    """Yield ``(full_module_path, module)`` for every submodule under ``block_name``."""
    for name, module in block.named_modules(prefix=block_name):
        yield name, module


def iter_block_linear_layers(
    block: nn.Module,
    block_name: str,
) -> Iterator[Tuple[str, nn.Linear]]:
    """Yield ``(full_layer_path, Linear)`` using the same naming as ``linear_quant``."""
    for name, module in iter_block_prefixed_modules(block, block_name):
        if isinstance(module, SUPPORTED_LAYER_TYPES):
            yield name, module


def linear_layer_qconfig_key(
    block_name: str,
    submodule_path: str,
    module: nn.Module | None = None,
) -> str:
    """Resolve global layer path per framework convention: ``{request.name}.{relative_path}``."""
    _ = module
    if block_name and submodule_path:
        return f"{block_name}.{submodule_path}"
    return block_name or submodule_path


__all__ = [
    "SUPPORTED_LAYER_TYPES",
    "iter_block_linear_layers",
    "iter_block_prefixed_modules",
    "linear_layer_qconfig_key",
]
