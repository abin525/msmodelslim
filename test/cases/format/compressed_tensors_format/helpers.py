#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

Test helpers for compressed_tensors_format unit tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional

import torch
import torch.nn as nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QDType, QParam, QScheme, QScope, QStorage

if TYPE_CHECKING:
    from msmodelslim.format.compressed_tensors_format.compressed_tensors import CompressedTensorsQuantFormat
    from msmodelslim.format.interface import ExportContext


class MockSafetensorsWriter:
    """In-memory safetensors writer for export tests."""

    def __init__(self) -> None:
        self.tensors: Dict[str, torch.Tensor] = {}
        self.closed = False

    def write(self, key: str, value: torch.Tensor) -> None:
        self.tensors[key] = value

    def close(self) -> None:
        self.closed = True


class MockSafetensorsWriterCreatorInfra:
    """Factory that returns MockSafetensorsWriter instances."""

    def __init__(self) -> None:
        self.created: List[MockSafetensorsWriter] = []
        self.last_args: tuple = ()

    def create_safetensors_writer(
        self, part_file_size: int, save_directory: str, save_prefix: str
    ) -> MockSafetensorsWriter:
        self.last_args = (part_file_size, save_directory, save_prefix)
        writer = MockSafetensorsWriter()
        self.created.append(writer)
        return writer


def make_w8a8_static_module(out_features: int = 4, in_features: int = 8) -> qir.W8A8StaticFakeQuantLinear:
    input_scale = torch.tensor([0.5], dtype=torch.float32)
    input_offset = torch.tensor([0.0], dtype=torch.float32)
    weight_scale = torch.ones(out_features, dtype=torch.float32) * 0.1
    weight = torch.randint(-128, 127, (out_features, in_features), dtype=torch.int8)
    bias = torch.zeros(out_features, dtype=torch.float32)

    x_q_param = QParam(
        scheme=QScheme(scope=QScope.PER_TENSOR, dtype=QDType.INT8, symmetric=False),
        ext={"scale": input_scale, "offset": input_offset},
    )
    w_q_param = QParam(
        scheme=QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT8, symmetric=True),
        ext={"scale": weight_scale},
    )
    w_q = QStorage(dtype=QDType.INT8, value=weight)
    return qir.W8A8StaticFakeQuantLinear(x_q_param, w_q_param, w_q, bias)


def make_w8a8_dynamic_module(out_features: int = 4, in_features: int = 8) -> qir.W8A8DynamicPerChannelFakeQuantLinear:
    weight_scale = torch.ones(out_features, dtype=torch.float32) * 0.1
    weight = torch.randint(-128, 127, (out_features, in_features), dtype=torch.int8)
    bias = torch.zeros(out_features, dtype=torch.float32)

    x_q_param = QParam(
        scheme=QScheme(scope=QScope.PER_TOKEN, dtype=QDType.INT8, symmetric=True),
        ext={"scale": torch.ones(1, dtype=torch.float32)},
    )
    w_q_param = QParam(
        scheme=QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT8, symmetric=True),
        ext={"scale": weight_scale},
    )
    w_q = QStorage(dtype=QDType.INT8, value=weight)
    return qir.W8A8DynamicPerChannelFakeQuantLinear(x_q_param, w_q_param, w_q, bias)


class QuantizedModel(nn.Module):
    """Minimal model wrapping a single QIR static layer."""

    def __init__(self, module: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.linear = module if module is not None else make_w8a8_static_module()


class MixedQuantFloatModel(nn.Module):
    """Model with one quantized layer and one float Linear for ignore inference."""

    def __init__(self) -> None:
        super().__init__()
        self.quant = make_w8a8_static_module()
        self.float_linear = nn.Linear(8, 4)


def make_compressed_tensors_quant_format(
    ctx: "ExportContext",
    writer_infra: MockSafetensorsWriterCreatorInfra,
    *,
    prepare: bool = False,
) -> "CompressedTensorsQuantFormat":
    """Construct ``CompressedTensorsQuantFormat`` for tests (shared factory)."""
    from msmodelslim.format.compressed_tensors_format.compressed_tensors import (
        CompressedTensorsQuantFormat,
        CompressedTensorsQuantFormatConfig,
    )

    config = CompressedTensorsQuantFormatConfig(save_directory=str(ctx.save_directory))
    fmt = CompressedTensorsQuantFormat(
        config=config,
        ctx=ctx,
        safetensors_writer_creator_infra=writer_infra,
    )
    if prepare:
        fmt.prepare_export()
    return fmt
