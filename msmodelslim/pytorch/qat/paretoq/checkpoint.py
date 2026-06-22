# Copyright (c) 2025, Huawei Technologies Co., Ltd. All rights reserved.
# pylint: disable=consider-using-from-import
"""Checkpoint load helpers for ParetoQ QAT (missing weight_clip_val keys)."""

from functools import wraps
from typing import Any, Dict, Set

import torch
import torch.nn as nn

from msmodelslim.pytorch.qat.paretoq.config import is_paretoq_qat_active, resolve_paretoq_quant_params
from msmodelslim.pytorch.qat.paretoq.weight_quant import init_weight_clip_from_weight

_WEIGHT_CLIP_SUFFIX = ".weight_clip_val"


def _paretoq_weight_clip_keys(state_dict: Dict[str, Any]) -> Set[str]:
    return {k for k in state_dict if k.endswith(_WEIGHT_CLIP_SUFFIX) or k == "weight_clip_val"}


def init_missing_paretoq_weight_clip_vals(module: nn.Module, state_dict: Dict[str, Any]) -> int:
    """Initialize weight_clip_val for modules when the checkpoint has no such key."""
    _, _, clip_init = resolve_paretoq_quant_params()

    initialized = 0
    for name, mod in module.named_modules():
        if not hasattr(mod, "weight_clip_val") or not hasattr(mod, "weight"):
            continue
        if mod.weight is None:
            continue
        key = f"{name}.weight_clip_val" if name else "weight_clip_val"
        if key in state_dict:
            continue
        with torch.no_grad():
            w_bits = getattr(mod, "_paretoq_w_bits", getattr(mod, "w_bits", 16))
            clip = init_weight_clip_from_weight(mod.weight, w_bits, clip_init).to(
                device=mod.weight_clip_val.device,
                dtype=mod.weight_clip_val.dtype,
            )
            mod.weight_clip_val.copy_(clip)
        initialized += 1
    return initialized


def paretoq_module_load_state_dict_wrapper(fn):
    """Allow loading pretrained checkpoints without ParetoQ weight_clip_val tensors."""

    @wraps(fn)
    def wrapper(self, state_dict, strict: bool = True, assign: bool = False):
        if not is_paretoq_qat_active():
            return fn(self, state_dict, strict=strict, assign=assign)

        model_clip_keys = _paretoq_weight_clip_keys(self.state_dict())
        ckpt_has_clip = _paretoq_weight_clip_keys(state_dict)
        clip_missing_from_ckpt = model_clip_keys - ckpt_has_clip

        if not clip_missing_from_ckpt:
            return fn(self, state_dict, strict=strict, assign=assign)

        result = fn(self, state_dict, strict=False, assign=assign)
        init_missing_paretoq_weight_clip_vals(self, state_dict)

        if strict:
            other_missing = [k for k in result.missing_keys if k not in clip_missing_from_ckpt]
            if other_missing:
                raise RuntimeError(
                    "Error(s) in loading state_dict for "
                    f"{self.__class__.__name__}:\n\tMissing key(s) in state_dict: {', '.join(other_missing)}"
                )
            return torch.nn.modules.module._IncompatibleKeys(
                missing_keys=[],
                unexpected_keys=list(result.unexpected_keys),
            )

        return result

    return wrapper
