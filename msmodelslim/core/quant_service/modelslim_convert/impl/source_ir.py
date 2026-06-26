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

虚拟模块源 IR 推断与 tensor 绑定（convert_design.md §5.3.2）。

识别优先级：module_rule 显式声明 → checkpoint 量化模式 → 模块级多证据判定。
``bind_tensors_for_module``：将 ``tensor_map`` 模板 ``{module}`` 展开为 catalog 中的实际 key。
"""

from __future__ import annotations

import fnmatch
import json
from functools import lru_cache
from pathlib import Path

from msmodelslim.core.quant_service.modelslim_convert.virtual_module import ModelFreeModule
from msmodelslim.core.convert.config import ConvertConfig, ModuleRule
from msmodelslim.core.convert.constants import WEIGHT_SCALE_INV_SUFFIX
from msmodelslim.core.convert.extend import (
    detect_checkpoint_profile,
    get_convert_extension_registry,
    source_format_for_ir,
)
from msmodelslim.core.convert.types import IRKind, SourceIR, TensorRef


def infer_source_ir(module: ModelFreeModule, config: ConvertConfig) -> SourceIR:
    """解析虚拟模块的源 IR，供 IRRouter 选路。"""
    rule_ir = _source_ir_from_module_rule(module, config)
    if rule_ir is not None:
        return rule_ir

    registry = get_convert_extension_registry()
    model_cfg = _load_model_config(config.model_path)
    profile = detect_checkpoint_profile(model_cfg)
    bindings = module.tensor_bindings

    kind = registry.decide_module_ir(profile, bindings)
    binding_inferred = False
    if kind == IRKind.FLOAT and profile.layout == "float":
        binding_kind = registry.infer_module_ir_from_bindings(bindings)
        if binding_kind is not None:
            kind = binding_kind
            binding_inferred = True

    if kind == IRKind.UNKNOWN:
        if config.defaults.on_unknown_source_ir == "passthrough":
            return SourceIR(
                kind=IRKind.FLOAT,
                source_format=source_format_for_ir(IRKind.FLOAT),
                confidence=0.5,
                evidence=["unknown_passthrough"],
            )
        return SourceIR(kind=IRKind.UNKNOWN, confidence=0.0, evidence=list(profile.evidence))

    if binding_inferred:
        mode = registry.get_mode_for_source_ir(kind)
        layout = mode.layout if mode is not None else profile.layout
        evidence = ["module_bindings", *profile.evidence]
    else:
        layout = profile.layout
        evidence = ["checkpoint_profile", *profile.evidence]
        if kind == IRKind.FLOAT and profile.layout != "float":
            evidence = ["checkpoint_profile_unquantized_layer", *profile.evidence]
    alias_hits = _alias_evidence(layout, bindings, registry)
    evidence.extend(alias_hits)

    return SourceIR(
        kind=kind,
        source_format=source_format_for_ir(kind),
        evidence=evidence,
    )


def bind_tensors_for_module(module_path: str, rule: ModuleRule, catalog_keys: set[str]) -> dict[str, TensorRef]:
    """
    按 module_rule.tensor_map 生成逻辑名 -> TensorRef（shard/dtype 由 virtual_tree enrich 后填充）。
    """
    bindings: dict[str, TensorRef] = {}
    for logical, pattern in rule.tensor_map.items():
        key = pattern.replace("{module}", module_path)
        if key not in catalog_keys:
            if logical in ("weight_scale", "weight_scale_inv", "scale"):
                inv = module_path + WEIGHT_SCALE_INV_SUFFIX
                if inv in catalog_keys:
                    key, logical = inv, "weight_scale_inv"
            elif logical == "scale":
                for suffix in ("weight_scale", "scales"):
                    candidate = f"{module_path}.{suffix}"
                    if candidate in catalog_keys:
                        key = candidate
                        break
        if key in catalog_keys:
            bindings[logical] = TensorRef(logical_name=logical, key=key, shard="", dtype="", shape=())
    return bindings


def _source_ir_from_module_rule(module: ModelFreeModule, config: ConvertConfig) -> SourceIR | None:
    for rule in config.module_rules:
        if not fnmatch.fnmatch(module.full_name, rule.match):
            continue
        if rule.source_ir is not None:
            return SourceIR(kind=rule.source_ir, source_format=rule.source_format, evidence=["module_rule"])
        if rule.source_format == "fp8_block":
            return SourceIR(kind=IRKind.FP8_BLOCK, source_format=rule.source_format, evidence=["module_rule"])
    return None


def _alias_evidence(layout: str, bindings: dict[str, TensorRef], registry) -> list[str]:
    mode = registry.get_mode_for_layout(layout)
    if mode is None:
        return []
    hits: list[str] = []
    keys = set(bindings.keys())
    for logical in mode.quant_marker_logicals:
        if logical in keys:
            hits.append(f"alias_hit={logical}")
    return hits


@lru_cache(maxsize=8)
def _load_model_config(model_path: str) -> dict:
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return {}
    return json.loads(cfg_path.read_text(encoding="utf-8"))
