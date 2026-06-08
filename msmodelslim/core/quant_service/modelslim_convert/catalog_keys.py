#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Catalog key sets for virtual-tree construction (which tensors are already bound)."""

from __future__ import annotations

from torch import nn

from msmodelslim.core.quant_service.modelslim_convert.virtual_module import ModelFreeModule
from msmodelslim.ir.kernels import WEIGHT_SCALE_INV_SUFFIX


def collect_bound_catalog_keys(tree: nn.Module) -> set[str]:
    """All checkpoint keys referenced by ``tensor_bindings`` on the virtual tree."""
    handled: set[str] = set()
    for mod in tree.modules():
        if isinstance(mod, ModelFreeModule):
            for ref in mod.tensor_bindings.values():
                handled.add(ref.key)
                fused = (ref.meta or {}).get("fused_from")
                if fused:
                    handled.add(fused)
    return handled
