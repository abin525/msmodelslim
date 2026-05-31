#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Test helpers for compressed_tensors_format unit tests."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from test.cases.format.compressed_tensors_format.stubs import install_compressed_tensors_stubs

install_compressed_tensors_stubs()

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QDType, QParam, QScheme, QScope, QStorage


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


def make_w8a8_dynamic_module(
    out_features: int = 4, in_features: int = 8
) -> qir.W8A8DynamicPerChannelFakeQuantLinear:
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
