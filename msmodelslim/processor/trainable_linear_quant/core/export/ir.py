#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Fake-quant IR export helpers for TLQ finalize."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QDType, QParam, QStorage, QScheme
from msmodelslim.utils.logging import get_logger

_MX_QDTYPES = frozenset({QDType.MXFP4, QDType.MXFP8})


def resolve_per_block_size(w_q_scheme: QScheme, group_size: int) -> int:
    """Return block/group size for scale expansion, or -1 if not applicable."""
    if w_q_scheme.dtype in _MX_QDTYPES:
        return w_q_scheme.dtype.mx_finfo.block_size
    if group_size > 0:
        return group_size
    return -1


def create_fake_quantizer(orig_layer: torch.nn.Linear) -> qir.AutoFakeQuantLinear:
    w_q_scheme: QScheme = orig_layer.weight_qconfig.to_scheme()
    group_size = orig_layer.weight_qconfig.ext.get("group_size", -1)

    weight = orig_layer.weight
    out_features, in_features = weight.shape[0], weight.shape[1]
    block_size = resolve_per_block_size(w_q_scheme, group_size)
    scale = torch.tensor(orig_layer.scale)
    offset = torch.tensor(orig_layer.zp)
    if block_size is not None and block_size > 0 and scale.numel() == out_features:
        n_blocks = (in_features + block_size - 1) // block_size
        scale = scale.reshape(out_features, 1).expand(out_features, n_blocks).contiguous()
        offset = offset.reshape(out_features, 1).expand(out_features, n_blocks).contiguous()
    else:
        scale = scale.reshape(out_features, -1).squeeze(1)
        offset = offset.reshape(out_features, -1).squeeze(1)

    get_logger().debug(
        "Creating fake quantizer: block_size=%s, scale_shape=%s, offset_shape=%s",
        block_size,
        scale.shape,
        offset.shape,
    )

    w_q_param = QParam(
        scheme=w_q_scheme,
        ext={
            "scale": scale,
            "offset": offset,
            "group_size": group_size,
            "axes": -1,
        },
    )
    x_q_scheme: QScheme = orig_layer.act_qconfig.to_scheme()
    x_q_param = QParam(scheme=x_q_scheme, ext={"axes": -1})
    w_q = QStorage(dtype=w_q_scheme.dtype, value=weight)

    get_logger().debug(
        "Fake quantizer parameters: weight_scheme=%s, activation_scheme=%s",
        w_q_scheme,
        x_q_scheme,
    )

    return qir.AutoFakeQuantLinear.create(x_q_param, w_q_param, w_q, orig_layer.bias)


def apply_hook_ir_to_fake_quantizer(
    orig_layer: nn.Linear,
    fake_quantizer: qir.AutoFakeQuantLinear,
) -> Tuple[qir.AutoFakeQuantLinear, int]:
    hook_count = 0
    result = fake_quantizer
    for hook in list(orig_layer._forward_pre_hooks.values()):
        if isinstance(hook, qir.HookIR):
            result = hook.wrapper_module(result)
            hook_count += 1
    return result, hook_count


__all__ = [
    "apply_hook_ir_to_fake_quantizer",
    "create_fake_quantizer",
    "resolve_per_block_size",
]
