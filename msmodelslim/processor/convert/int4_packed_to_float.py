#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""IR edge: INT4_PACKED -> FLOAT (bf16 ``nn.Linear``)."""

from __future__ import annotations

import torch
from torch import nn

from msmodelslim.core.quant_service.modelslim_convert.virtual_module import ModelFreeLinear
from msmodelslim.core.convert.protocol import ConvertContext
from msmodelslim.core.convert.types import IRKind, LossLevel
from msmodelslim.ir.kernels import unpack_from_int32, weight_dequant_per_group
from msmodelslim.processor.convert.base import BaseConvertProcessor
from msmodelslim.utils.exception import SchemaValidateError


class Int4PackedToFloatProcessor(BaseConvertProcessor):
    name = "Int4PackedToFloatProcessor"
    src_ir = IRKind.INT4_PACKED
    dst_ir = IRKind.FLOAT
    loss_level = LossLevel.LOSSLESS.value

    def transform(self, module: nn.Module, context: ConvertContext) -> nn.Module:
        if not isinstance(module, ModelFreeLinear):
            return module

        packed = getattr(module, "weight_packed", None)
        scale = getattr(module, "weight_scale", None)
        shape = getattr(module, "weight_shape", None)
        if packed is None or scale is None or shape is None:
            missing = [
                logical
                for logical, tensor in (
                    ("weight_packed", packed),
                    ("weight_scale", scale),
                    ("weight_shape", shape),
                )
                if tensor is None
            ]
            raise SchemaValidateError(f"INT4_PACKED module {module.full_name} missing tensor(s): {', '.join(missing)}")

        unpacked_weight = unpack_from_int32(
            packed.to(torch.int32),
            num_bits=4,
            shape=shape,
            packed_dim=_packed_dim(context),
        )
        weight_bf16 = weight_dequant_per_group(unpacked_weight, scale)

        bias = getattr(module, "bias", None)
        out = nn.Linear(weight_bf16.shape[1], weight_bf16.shape[0], bias=bias is not None)
        out.weight = nn.Parameter(weight_bf16, requires_grad=False)
        if bias is not None:
            out.bias = nn.Parameter(bias.to(torch.bfloat16), requires_grad=False)
        return out


def _packed_dim(context: ConvertContext) -> int:
    value = getattr(context.config.policy, "int4_packed_dim", 1)
    if int(value) not in (0, 1):
        raise SchemaValidateError(f"policy.int4_packed_dim must be 0 or 1, got {value}.")
    return int(value)
