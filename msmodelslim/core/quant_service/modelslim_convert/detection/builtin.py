#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

内置量化格式识别与 auto route 注册。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from msmodelslim.core.convert.extend import ConvertExtensionRegistry, SourceIRBinding
from msmodelslim.core.convert.quant_mode import (
    CheckpointProfile,
    QuantMode,
    _FLOAT_DTYPES,
    resolve_num_bits,
    resolve_torch_dtype,
)
from msmodelslim.core.convert.types import IRKind


@dataclass
class FloatQuantMode(QuantMode):
    name: str = "float"
    quant_method: str | None = None
    source_ir: IRKind = IRKind.FLOAT
    layout: str = "float"
    source_format: str = "bf16"
    tensor_aliases: dict[str, frozenset[str]] = field(
        default_factory=lambda: {"weight": frozenset({"weight"})},
    )

    def validate_config(self, cfg: dict, qcfg: dict | None) -> None:
        return

    def build_profile(self, cfg: dict, qcfg: dict | None) -> CheckpointProfile:
        torch_dtype = resolve_torch_dtype(cfg)
        evidence: list[str] = ["no_quantization_config"]
        if torch_dtype in _FLOAT_DTYPES:
            evidence.append(f"torch_dtype={torch_dtype}")
        return CheckpointProfile(layout=self.layout, quant_method=None, evidence=tuple(evidence))


@dataclass
class Fp8BlockQuantMode(QuantMode):
    name: str = "fp8_block"
    quant_method: str = "fp8"
    source_ir: IRKind = IRKind.FP8_BLOCK
    layout: str = "fp8_block"
    source_format: str = "fp8_block"
    tensor_aliases: dict[str, frozenset[str]] = field(
        default_factory=lambda: {
            "weight": frozenset({"weight"}),
            "weight_scale_inv": frozenset({"weight_scale_inv", "weight_scale", "scales"}),
        },
    )
    quant_marker_logicals: frozenset[str] = field(
        default_factory=lambda: frozenset({"weight_scale_inv", "weight_scale", "scales"}),
    )

    def validate_config(self, cfg: dict, qcfg: dict | None) -> None:
        if qcfg is None:
            raise ValueError("quantization_config is required for fp8 convert")
        fmt = qcfg.get("fmt", "e4m3")
        if fmt != "e4m3":
            raise ValueError(f"unsupported fp8 fmt: {fmt!r}; only 'e4m3' is supported for convert")

    def build_profile(self, cfg: dict, qcfg: dict | None) -> CheckpointProfile:
        if qcfg is None:
            raise ValueError("quantization_config is required for fp8 convert")
        fmt = qcfg.get("fmt", "e4m3")
        return CheckpointProfile(
            layout=self.layout,
            quant_method=self.quant_method,
            fmt=fmt,
            evidence=("quant_method=fp8", f"fmt={fmt}"),
        )


@dataclass
class Int4PackedQuantMode(QuantMode):
    name: str = "int4_packed"
    quant_method: str = "compressed-tensors"
    source_ir: IRKind = IRKind.INT4_PACKED
    layout: str = "compressed-tensors"
    source_format: str = "int4_per_group"
    tensor_aliases: dict[str, frozenset[str]] = field(
        default_factory=lambda: {
            "weight_packed": frozenset({"weight_packed"}),
            "weight_scale": frozenset({"weight_scale", "scales"}),
            "weight_shape": frozenset({"weight_shape"}),
            "weight_zero_point": frozenset({"weight_zero_point", "qzeros"}),
            "bias": frozenset({"bias"}),
        },
    )
    quant_marker_logicals: frozenset[str] = field(
        default_factory=lambda: frozenset({"weight_packed"}),
    )

    def validate_config(self, cfg: dict, qcfg: dict | None) -> None:
        if qcfg is None:
            raise ValueError("quantization_config is required for int4 packed convert")
        disk_format = qcfg.get("format")
        if disk_format != "pack-quantized":
            raise ValueError(
                f"unsupported compressed-tensors format: {disk_format!r}; "
                f"only 'pack-quantized' is supported for convert",
            )
        num_bits = resolve_num_bits(qcfg)
        if num_bits != 4:
            raise ValueError(
                f"unsupported compressed-tensors num_bits: {num_bits!r}; only 4-bit is supported for convert",
            )

    def build_profile(self, cfg: dict, qcfg: dict | None) -> CheckpointProfile:
        if qcfg is None:
            raise ValueError("quantization_config is required for int4 packed convert")
        disk_format = qcfg.get("format")
        num_bits = resolve_num_bits(qcfg)
        return CheckpointProfile(
            layout=self.layout,
            quant_method=self.quant_method,
            format=disk_format,
            num_bits=num_bits,
            evidence=(
                "quant_method=compressed-tensors",
                f"format={disk_format}",
                f"num_bits={num_bits}",
            ),
        )


@dataclass
class GptqQuantMode(QuantMode):
    name: str = "gptq"
    quant_method: str = "gptq"
    source_ir: IRKind = IRKind.GPTQ_INT4
    layout: str = "gptq"
    source_format: str = "gptq_int4"
    tensor_aliases: dict[str, frozenset[str]] = field(
        default_factory=lambda: {
            "qweight": frozenset({"qweight"}),
            "scales": frozenset({"scales", "weight_scale"}),
            "qzeros": frozenset({"qzeros", "weight_zero_point"}),
            "g_idx": frozenset({"g_idx", "weight_g_idx"}),
            "bias": frozenset({"bias"}),
        },
    )
    quant_marker_logicals: frozenset[str] = field(
        default_factory=lambda: frozenset({"qweight"}),
    )

    def validate_config(self, cfg: dict, qcfg: dict | None) -> None:
        if qcfg is None:
            raise ValueError("quantization_config is required for gptq convert")
        bits = int(qcfg.get("bits", 0))
        if bits != 4:
            raise ValueError(f"unsupported gptq bits: {bits!r}; only 4-bit is supported for convert")

    def build_profile(self, cfg: dict, qcfg: dict | None) -> CheckpointProfile:
        if qcfg is None:
            raise ValueError("quantization_config is required for gptq convert")
        bits = int(qcfg.get("bits", 4))
        sym = _resolve_gptq_symmetric(qcfg)
        return CheckpointProfile(
            layout=self.layout,
            quant_method=self.quant_method,
            num_bits=bits,
            sym=sym,
            desc_act=bool(qcfg.get("desc_act", False)),
            group_size=int(qcfg.get("group_size", 128)),
            evidence=(
                "quant_method=gptq",
                f"bits={bits}",
                f"sym={sym}",
                f"desc_act={bool(qcfg.get('desc_act', False))}",
            ),
        )


def _resolve_gptq_symmetric(qcfg: dict) -> bool:
    if "sym" in qcfg:
        return bool(qcfg["sym"])
    if "symmetric" in qcfg:
        return bool(qcfg["symmetric"])
    return True


def register_builtin_extensions(registry: ConvertExtensionRegistry | None = None) -> None:
    from msmodelslim.core.convert.extend import get_convert_extension_registry

    reg = registry or get_convert_extension_registry()
    if reg._builtin_loaded:
        return

    for mode in (FloatQuantMode(), Fp8BlockQuantMode(), Int4PackedQuantMode(), GptqQuantMode()):
        reg.register_quant_mode(mode)

    reg.register_source_ir_binding(
        IRKind.FP8_BLOCK,
        SourceIRBinding(
            source_format="fp8_block",
            tensor_map={
                "weight": "{module}.weight",
                "weight_scale_inv": "{module}.weight_scale_inv",
            },
        ),
    )
    reg.register_source_ir_binding(
        IRKind.INT4_PACKED,
        SourceIRBinding(
            source_format="int4_per_group",
            tensor_map={
                "weight_packed": "{module}.weight_packed",
                "weight_scale": "{module}.weight_scale",
                "weight_shape": "{module}.weight_shape",
                "weight_zero_point": "{module}.weight_zero_point",
                "bias": "{module}.bias",
            },
        ),
    )
    reg.register_source_ir_binding(
        IRKind.GPTQ_INT4,
        SourceIRBinding(
            source_format="gptq_int4",
            tensor_map={
                "qweight": "{module}.qweight",
                "scales": "{module}.scales",
                "qzeros": "{module}.qzeros",
                "g_idx": "{module}.g_idx",
                "bias": "{module}.bias",
            },
        ),
    )
    reg.register_source_ir_binding(
        IRKind.FLOAT,
        SourceIRBinding(source_format="bf16", tensor_map={"weight": "{module}.weight"}),
    )

    reg.register_auto_route(IRKind.FP8_BLOCK, IRKind.FLOAT, [IRKind.FP8_BLOCK, IRKind.FLOAT])
    reg.register_auto_route(IRKind.INT4_PACKED, IRKind.FLOAT, [IRKind.INT4_PACKED, IRKind.FLOAT])
    reg.register_auto_route(IRKind.GPTQ_INT4, IRKind.FLOAT, [IRKind.GPTQ_INT4, IRKind.FLOAT])
    reg.register_auto_route(
        IRKind.FP8_BLOCK,
        IRKind.W8A8_MXFP8,
        [IRKind.FP8_BLOCK, IRKind.FLOAT, IRKind.W8A8_MXFP8],
    )
    reg.register_auto_route(IRKind.FLOAT, IRKind.W8A8_MXFP8, [IRKind.FLOAT, IRKind.W8A8_MXFP8])

    reg._builtin_loaded = True
