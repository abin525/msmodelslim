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

QuantMode：量化模式抽象（checkpoint 识别 + 模块级判定 + 后缀别名）。

扩展者实现本模块中的 ``QuantMode`` 子类，通过 ``register_quant_mode`` 注册即可。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from msmodelslim.core.convert.types import IRKind, TensorRef

_FLOAT_DTYPES = frozenset({"bfloat16", "float16", "bf16", "fp16"})


@dataclass(frozen=True)
class CheckpointProfile:
    """Checkpoint 级量化格式识别结果。"""

    layout: str
    quant_method: str | None = None
    fmt: str | None = None
    format: str | None = None
    num_bits: int | None = None
    sym: bool | None = None
    desc_act: bool | None = None
    group_size: int | None = None
    evidence: tuple[str, ...] = ()


@dataclass
class QuantMode(ABC):
    """Checkpoint 级量化模式描述与模块级 IR 判定。"""

    name: str
    quant_method: str | None
    source_ir: IRKind
    layout: str
    source_format: str
    tensor_aliases: dict[str, frozenset[str]] = field(default_factory=dict)
    quant_marker_logicals: frozenset[str] = field(default_factory=frozenset)

    @abstractmethod
    def validate_config(self, cfg: dict, qcfg: dict | None) -> None:
        """不合法时 raise ``ValueError``；浮点模式 ``qcfg`` 可为 ``None``。"""

    @abstractmethod
    def build_profile(self, cfg: dict, qcfg: dict | None) -> CheckpointProfile:
        """产出 checkpoint 级 profile 与 evidence。"""

    def decide_module_ir(
        self,
        profile: CheckpointProfile,
        bindings: dict[str, TensorRef],
    ) -> IRKind:
        """在 checkpoint 模式约束下判定单层源 IR。"""
        keys = set(bindings.keys())
        if self.quant_marker_logicals:
            if keys & self.quant_marker_logicals:
                return self.source_ir
            if self._has_fp8_weight_dtype(bindings):
                return self.source_ir
            if module_has_fp8_scale(bindings) and self.source_ir == IRKind.FP8_BLOCK:
                return self.source_ir
            if "weight" in keys:
                return IRKind.FLOAT
            return IRKind.UNKNOWN

        if "weight" in keys:
            return IRKind.FLOAT
        return IRKind.UNKNOWN

    @staticmethod
    def _has_fp8_weight_dtype(bindings: dict[str, TensorRef]) -> bool:
        weight = bindings.get("weight")
        if weight is None or not weight.dtype:
            return False
        dtype = weight.dtype.lower()
        return "float8" in dtype or "fp8" in dtype


def tensor_map_from_aliases(mode: QuantMode) -> dict[str, str]:
    """由 ``tensor_aliases`` 生成默认 ``SourceIRBinding.tensor_map`` 模板。"""
    out: dict[str, str] = {}
    for logical, aliases in mode.tensor_aliases.items():
        if not aliases:
            continue
        preferred = sorted(aliases, key=len)[0]
        out[logical] = f"{{module}}.{preferred}"
    return out


def all_physical_suffixes(modes: tuple[QuantMode, ...]) -> tuple[str, ...]:
    """收集所有已注册模式的物理后缀（带点），按长度降序便于最长匹配。"""
    suffixes: set[str] = set()
    for mode in modes:
        for aliases in mode.tensor_aliases.values():
            for alias in aliases:
                suffixes.add(f".{alias}")
    return tuple(sorted(suffixes, key=len, reverse=True))


def resolve_torch_dtype(cfg: dict) -> str | None:
    dt = cfg.get("torch_dtype")
    if dt is None:
        return None
    return str(dt).replace("torch.", "")


def resolve_num_bits(qcfg: dict) -> int | None:
    for group in qcfg.get("config_groups", {}).values():
        weights = group.get("weights") or {}
        bits = weights.get("num_bits")
        if bits is not None:
            return int(bits)
    bits = qcfg.get("num_bits")
    if bits is not None:
        return int(bits)
    return None


def module_has_fp8_scale(bindings: dict[str, TensorRef]) -> bool:
    keys = set(bindings.keys())
    if keys & {"weight_scale_inv", "weight_scale", "scales"}:
        return True
    return any(k.endswith("scale_inv") for k in keys)


__all__ = [
    "CheckpointProfile",
    "QuantMode",
    "tensor_map_from_aliases",
    "all_physical_suffixes",
    "resolve_torch_dtype",
    "resolve_num_bits",
    "module_has_fp8_scale",
    "_FLOAT_DTYPES",
]
