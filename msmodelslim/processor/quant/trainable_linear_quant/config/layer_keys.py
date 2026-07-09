#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Layer path conventions for qconfig lookup across TLQ phases."""

from __future__ import annotations

import torch
from torch import nn

SUPPORTED_LAYER_TYPES = (torch.nn.Linear,)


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


__all__ = ["SUPPORTED_LAYER_TYPES", "linear_layer_qconfig_key"]
