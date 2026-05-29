#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
compressed-tensors QuantizationScheme 预设，与 msmodelslim QIR 模块一一对应。

每个 PRESET 名称对应 ``msmodelslim.ir`` 中一个 ``AutoFakeQuantLinear`` 子类；
``QIR_MODULE_PRESET_MAP`` 提供 QIR 类型 → preset 名称的反向索引。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, Type
from msmodelslim import logger
from msmodelslim.format.compressed_tensors_format.config.base import QuantizationFormat
from msmodelslim.format.compressed_tensors_format.quantization.quant_args import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from pydantic import BaseModel, ConfigDict, model_validator
from torch import nn

import msmodelslim.ir as qir
# MX block 量化默认 block/group 大小，与 QDType.mx_finfo.block_size 一致。
_MX_BLOCK_SIZE = 32
# INT4 group 量化常用默认 group_size（可被模块上的 group_size 覆盖）。
_INT4_GROUP_SIZE = 128

__all__ = [
    "QuantizationScheme",
    "preset_name_to_scheme",
    "scheme_for_qir_module",
]


class QuantizationScheme(BaseModel):
    """
    compressed-tensors 层组量化方案，描述 weights / input_activations 的 QuantizationArgs。

    :param targets: 目标模块列表，通常为 ``["Linear"]``
    :param weights: 权重量化参数
    :param input_activations: 输入激活量化参数；仅权重量化时为 ``None``
    :param output_activations: 输出激活量化参数
    :param format: 层压缩格式
    """

    targets: list[str]
    weights: QuantizationArgs | None = None
    input_activations: QuantizationArgs | None = None
    output_activations: QuantizationArgs | None = None
    format: QuantizationFormat | None = None

    @model_validator(mode="after")
    def validate_model_after(model: "QuantizationScheme") -> "QuantizationScheme":
        inputs = model.input_activations
        outputs = model.output_activations
        weights = model.weights
        fmt = model.format

        if inputs is not None:
            if (
                inputs.strategy == QuantizationStrategy.GROUP
                and inputs.dynamic is True
            ):
                raise NotImplementedError(
                    "Static and local group-wise activation "
                    "quantization is not supported"
                )

            if inputs.strategy not in (
                QuantizationStrategy.TOKEN,
                QuantizationStrategy.TENSOR,
                QuantizationStrategy.GROUP,
                QuantizationStrategy.TENSOR_GROUP,
                QuantizationStrategy.ATTN_HEAD,
            ):
                raise NotImplementedError(
                    f"Using {inputs.strategy} strategy is not supported for "
                    "activation quantization"
                )

            if inputs.actorder is not None:
                raise ValueError("Cannot apply actorder to input activations")

        if outputs is not None and outputs.actorder is not None:
            raise ValueError("Cannot apply actorder to output activations")

        if fmt == QuantizationFormat.mixed_precision:
            raise ValueError(
                "mixed-precision cannot be set as a format for a QuantizationScheme"
            )

        if (
            inputs
            and weights
            and weights.strategy == QuantizationStrategy.GROUP
            and inputs.strategy == QuantizationStrategy.GROUP
            and weights.group_size != inputs.group_size
        ):
            logger.warning(
                "GROUP strategy on weights and input_activations with different "
                "group sizes (%s vs %s) may complicate fused kernels; consider "
                "TENSOR_GROUP or matching group sizes",
                weights.group_size,
                inputs.group_size,
            )

        return model

    model_config = ConfigDict(extra="forbid")


def scheme_for_qir_module(module: nn.Module, targets: list[str] | None = None) -> QuantizationScheme | None:
    """由 QIR 模块实例构造对应的 ``QuantizationScheme``。"""
    preset = QIR_MODULE_PRESET_MAP.get(type(module))
    if preset is None:
        return None
    return preset_name_to_scheme(preset, targets or ["Linear"])


def preset_name_to_scheme(name: str, targets: list[str]) -> QuantizationScheme:
    """由 preset 名称构造 ``QuantizationScheme``。"""
    name = name.upper()
    if name not in PRESET_SCHEMES:
        available = list(PRESET_SCHEMES.keys())
        logger.error("Unknown preset scheme %s, available presets: %s", name, available)
        raise KeyError(
            f"Unknown preset scheme name {name}, "
            f"available names: {available}"
        )
    scheme_args = deepcopy(PRESET_SCHEMES[name])
    return QuantizationScheme(targets=targets, **scheme_args)


# ---------------------------------------------------------------------------
# QIR 对齐的 preset 定义
# ---------------------------------------------------------------------------

UNQUANTIZED: dict = {}

# W8A8StaticFakeQuantLinear: int8_per_tensor(asym) × int8_per_channel(sym)
W8A8_STATIC = dict(
    format=QuantizationFormat.int_quantized,
    weights=QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
    ),
    input_activations=QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.TENSOR,
        symmetric=False,
        dynamic=False,
    ),
)

# W8A8DynamicPerChannelFakeQuantLinear: int8_per_token(sym) × int8_per_channel(sym)
W8A8_DYNAMIC = dict(
    format=QuantizationFormat.int_quantized,
    weights=QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
    ),
    input_activations=QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.TOKEN,
        symmetric=True,
        dynamic=True,
    ),
)

PRESET_SCHEMES: Dict[str, dict] = {
    "UNQUANTIZED": UNQUANTIZED,
    # W8A8 系列
    "W8A8_STATIC": W8A8_STATIC,
    "W8A8_DYNAMIC": W8A8_DYNAMIC,
}

QIR_MODULE_PRESET_MAP: Dict[Type[nn.Module], str] = {
    qir.W8A8StaticFakeQuantLinear: "W8A8_STATIC",
    qir.W8A8DynamicPerChannelFakeQuantLinear: "W8A8_DYNAMIC",
}
