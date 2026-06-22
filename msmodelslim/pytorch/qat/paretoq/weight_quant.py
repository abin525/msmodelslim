# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2025, Huawei Technologies Co., Ltd. All rights reserved.
# pylint: disable=consider-using-in

import math

import torch

from msmodelslim.pytorch.qat.paretoq.ops import LsqBinaryTernaryExtension, StretchedElasticQuant

WEIGHT_CLIP_INIT_AMAX = "amax"
WEIGHT_CLIP_INIT_MEAN2_SQRT_QP = "mean2_sqrt_qp"
WEIGHT_CLIP_INIT_CHOICES = (WEIGHT_CLIP_INIT_AMAX, WEIGHT_CLIP_INIT_MEAN2_SQRT_QP)


def fake_quant_weight(
    real_weights: torch.Tensor,
    weight_clip_val: torch.Tensor,
    w_bits: int,
    weight_layerwise: bool,
) -> torch.Tensor:
    """Apply ParetoQ / LSQ fake-quantization on a 2D weight tensor (out_features, in_features)."""
    if w_bits >= 16:
        return real_weights
    if w_bits == 2 or w_bits == 0:
        return StretchedElasticQuant.apply(real_weights, weight_clip_val, w_bits, weight_layerwise).to(
            real_weights.dtype
        )
    if w_bits <= 4:
        return LsqBinaryTernaryExtension.apply(real_weights, weight_clip_val, w_bits, weight_layerwise).to(
            real_weights.dtype
        )
    raise NotImplementedError(f"ParetoQ fake quant for w_bits={w_bits} is not implemented")


def paretoq_weight_qp(w_bits: int) -> int:
    """Positive quant upper bound Qp, aligned with ops.LsqBinaryTernaryExtension."""
    if w_bits >= 16 or w_bits == 1 or w_bits == 0:
        return 1
    return 2 ** (w_bits - 1) - 1


def _init_weight_clip_amax(weight: torch.Tensor, w_bits: int) -> torch.Tensor:
    """Per-output-row LSQ step-size init: amax / Qp so max |w| maps to Qp."""
    clip = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-5)
    return clip / paretoq_weight_qp(w_bits)


def _init_weight_clip_mean2_sqrt_qp(weight: torch.Tensor, w_bits: int) -> torch.Tensor:
    """Per-output-row init: 2 * mean(|w|) / sqrt(Qp)."""
    qp = paretoq_weight_qp(w_bits)
    clip = 2.0 * weight.abs().mean(dim=1, keepdim=True) / math.sqrt(qp)
    return clip.clamp(min=1e-5)


def init_weight_clip_from_weight(
    weight: torch.Tensor,
    w_bits: int,
    init_method: str = WEIGHT_CLIP_INIT_AMAX,
) -> torch.Tensor:
    """Initialize per-output-row weight_clip_val (LSQ alpha)."""
    if init_method == WEIGHT_CLIP_INIT_AMAX:
        fn = _init_weight_clip_amax
    elif init_method == WEIGHT_CLIP_INIT_MEAN2_SQRT_QP:
        fn = _init_weight_clip_mean2_sqrt_qp
    else:
        raise ValueError(f"Unknown weight_clip init_method={init_method!r}; choices: {WEIGHT_CLIP_INIT_CHOICES}")
    with torch.no_grad():
        return fn(weight, w_bits).clone()
