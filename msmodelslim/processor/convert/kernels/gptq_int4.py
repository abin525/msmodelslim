#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.
Copyright 2024-2025 qubitium@modelcloud.ai
Copyright 2024-2025 ModelCloud.ai

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

GPTQ int4 checkpoint dequant (AutoGPTQ / GPTQModel safetensors layout).

Used by ``GptqInt4ToFloatProcessor`` (GPTQ_INT4 → FLOAT).
"""

from __future__ import annotations

import torch


def unpack_cols(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack column-major int32 words to ``[rows, cols * pack_factor]``."""
    pack_bits = packed.element_size() * 8
    pack_factor = pack_bits // bits
    mask = (1 << bits) - 1
    packed_uint = packed.to(torch.int64) & ((1 << pack_bits) - 1)
    rows, cols = packed.shape
    result = torch.empty(rows, cols * pack_factor, dtype=torch.int32, device=packed.device)
    for i in range(pack_factor):
        result[:, i::pack_factor] = ((packed_uint >> (i * bits)) & mask).to(torch.int32)
    return result


def unpack_rows(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack row-major int32 words to ``[rows * pack_factor, cols]``."""
    pack_bits = packed.element_size() * 8
    pack_factor = pack_bits // bits
    mask = (1 << bits) - 1
    packed_uint = packed.to(torch.int64) & ((1 << pack_bits) - 1)
    rows, cols = packed.shape
    result = torch.empty(rows * pack_factor, cols, dtype=torch.int32, device=packed.device)
    for i in range(pack_factor):
        result[i::pack_factor, :] = ((packed_uint >> (i * bits)) & mask).to(torch.int32)
    return result


def uses_gptq_v1_qzeros(quant_cfg: dict) -> bool:
    checkpoint_format = str(quant_cfg.get("checkpoint_format") or "gptq").strip().lower()
    return checkpoint_format in {"gptq", "gemm"}


def correct_gptq_v1_qzeros(qzeros: torch.Tensor, bits: int) -> torch.Tensor:
    """GPTQ v1 stores ``qzeros`` with a +1 offset in packed form."""
    zeros = unpack_cols(qzeros, bits)
    shifted = (zeros + 1) & ((1 << bits) - 1)
    return _pack_cols(shifted, bits, pack_dtype=qzeros.dtype)


def _pack_cols(values: torch.Tensor, bits: int, *, pack_dtype: torch.dtype) -> torch.Tensor:
    pack_bits = torch.empty((), dtype=pack_dtype).element_size() * 8
    pack_factor = pack_bits // bits
    rows, cols = values.shape
    mask = (1 << bits) - 1
    packed = torch.zeros(rows, cols // pack_factor, dtype=pack_dtype, device=values.device)
    values_uint = values.to(torch.int64) & mask
    for i in range(pack_factor):
        packed |= (values_uint[:, i::pack_factor] << (i * bits)).to(pack_dtype)
    return packed


def resolve_gptq_symmetric(quant_cfg: dict) -> bool:
    if "sym" in quant_cfg:
        return bool(quant_cfg["sym"])
    if "symmetric" in quant_cfg:
        return bool(quant_cfg["symmetric"])
    return True


def resolve_g_idx(
    g_idx: torch.Tensor | None,
    *,
    in_features: int,
    num_groups: int,
    desc_act: bool,
) -> torch.Tensor:
    if g_idx is not None:
        return g_idx.to(torch.long)
    if desc_act:
        raise ValueError("GPTQ desc_act=true requires g_idx tensor in checkpoint")
    group_size = max(in_features // num_groups, 1)
    return torch.div(torch.arange(in_features, dtype=torch.long), group_size, rounding_mode="floor").clamp(
        max=num_groups - 1,
    )


def gptq_dequant_to_linear_weight(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    bits: int = 4,
    sym: bool = True,
    qzeros: torch.Tensor | None = None,
    g_idx: torch.Tensor | None = None,
    quant_cfg: dict | None = None,
) -> torch.Tensor:
    """
    Dequantize GPTQ buffers to ``nn.Linear.weight`` layout ``[out_features, in_features]``.
    """
    if bits != 4:
        raise ValueError(f"only 4-bit GPTQ dequant is supported, got bits={bits}")

    quant_cfg = quant_cfg or {}
    weight_int = unpack_rows(qweight, bits)
    in_features, out_features = weight_int.shape
    num_groups = scales.shape[0]

    g_idx_t = resolve_g_idx(
        g_idx,
        in_features=in_features,
        num_groups=num_groups,
        desc_act=bool(quant_cfg.get("desc_act", False)),
    )

    scales_full = scales.to(torch.float32)[g_idx_t]

    # sym=true 时 checkpoint 里虽可能仍带 qzeros 占位，但应按对称零点反量化；
    # 走 qzeros+v1 校正会与原始 BF16 偏差显著（cosine ~0.92 vs ~0.99）。
    if qzeros is not None and not sym:
        qzeros_work = qzeros
        if uses_gptq_v1_qzeros(quant_cfg):
            qzeros_work = correct_gptq_v1_qzeros(qzeros_work, bits)
        zeros = unpack_cols(qzeros_work, bits)
        zeros_full = zeros.to(torch.float32)[g_idx_t]
        weight = (weight_int.to(torch.float32) - zeros_full) * scales_full
    elif sym:
        zero_point = float(1 << (bits - 1))
        weight = (weight_int.to(torch.float32) - zero_point) * scales_full
    else:
        raise ValueError("asymmetric GPTQ requires qzeros tensor")

    return weight.t().contiguous()
