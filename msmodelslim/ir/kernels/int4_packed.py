#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# Copyright (c) 2026-2026 Huawei Technologies Co., Ltd. All rights reserved.
# Licensed under the Apache License, Version 2.0
#
# Part of the code in this file is modified from compressed-tensors
# (https://github.com/vllm-project/compressed-tensors)
# Copyright (c) Neuralmagic, Inc. All rights reserved.

"""
INT4 packed checkpoint kernels.

Supported layout:
  - ``{module}.weight_packed``: int32 tensor packing eight 4-bit values per int32
  - ``{module}.weight_scale``: per-group scale, shape ``(out_features, groups)``
  - ``{module}.weight_shape``: original unpacked weight shape ``(out_features, in_features)``
"""

from __future__ import annotations

from typing import Literal

import torch

from msmodelslim.utils.exception import SchemaValidateError

WEIGHT_PACKED_SUFFIX = ".weight_packed"
WEIGHT_SCALE_SUFFIX = ".weight_scale"
WEIGHT_SHAPE_SUFFIX = ".weight_shape"


def unpack_from_int32(
    value: torch.Tensor,
    num_bits: int,
    shape: torch.Size | torch.Tensor | tuple[int, ...] | list[int],
    packed_dim: Literal[0, 1] = 1,
) -> torch.Tensor:
    """Unpack low-bit values stored in int32 and return signed int8 values."""
    if value.dtype != torch.int32:
        raise SchemaValidateError(f"Expected {torch.int32} but got {value.dtype}, aborting unpack.")
    if num_bits <= 0 or num_bits > 8:
        raise SchemaValidateError("Unpacking is only supported for 1 to 8 bits.")
    if 32 % num_bits != 0:
        raise SchemaValidateError(f"num_bits must divide 32, got {num_bits}.")
    if packed_dim not in (0, 1):
        raise SchemaValidateError(f"packed_dim must be 0 or 1, got {packed_dim}.")

    shape_tuple = _normalize_shape(shape)
    if len(shape_tuple) != 2:
        raise SchemaValidateError(f"Only 2D packed weights are supported, got shape {shape_tuple}.")

    pack_factor = 32 // num_bits
    mask = (1 << num_bits) - 1

    if packed_dim == 1:
        unpacked = torch.empty(
            (value.shape[0], value.shape[1] * pack_factor),
            device=value.device,
            dtype=torch.int32,
        )
        for i in range(pack_factor):
            unpacked[:, i::pack_factor] = (value >> (num_bits * i)) & mask
        unpacked = unpacked[:, : shape_tuple[1]]
    else:
        unpacked = torch.empty(
            (value.shape[0] * pack_factor, value.shape[1]),
            device=value.device,
            dtype=torch.int32,
        )
        for i in range(pack_factor):
            unpacked[i::pack_factor, :] = (value >> (num_bits * i)) & mask
        unpacked = unpacked[: shape_tuple[0], :]

    return (unpacked - (1 << (num_bits - 1))).to(torch.int8)


def weight_dequant_per_group(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize signed INT4 per-group weights to bf16."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise SchemaValidateError(
            f"Expected 2D weight and scale, got weight={tuple(weight.shape)}, scale={tuple(scale.shape)}."
        )

    out_features, in_features = weight.shape
    scale_rows, groups = scale.shape
    if scale_rows != out_features:
        raise SchemaValidateError(f"Mismatch in scale rows ({scale_rows}) and weight rows ({out_features}).")
    if groups <= 0 or in_features % groups != 0:
        raise SchemaValidateError(f"Weight columns ({in_features}) must be divisible by scale groups ({groups}).")

    group_size = in_features // groups
    dequant = (
        weight.to(torch.float32).reshape(out_features, groups, group_size) * scale.to(torch.float32).unsqueeze(-1)
    ).reshape(out_features, in_features)
    return dequant.to(torch.bfloat16)


def _normalize_shape(shape: torch.Size | torch.Tensor | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if isinstance(shape, torch.Tensor):
        return tuple(int(v) for v in shape.detach().cpu().tolist())
    return tuple(int(v) for v in shape)
