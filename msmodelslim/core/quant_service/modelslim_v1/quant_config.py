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
"""

from copy import deepcopy
from typing import Any, List, Optional

from pydantic import BaseModel, Field
from typing_extensions import Self

from msmodelslim.core.const import RunnerType
from msmodelslim.processor.base import AutoProcessorConfigList
from .save.saver import AutoSaverConfigList
from ..interface import BaseQuantConfig


_QUAROT_QKV_4BIT_PATTERNS = ["*.q_proj", "*.k_proj", "*.v_proj"]
_QUAROT_ATTENTION_4BIT_PATTERNS = ["*.o_proj", "*.out_proj"]


class PriorStageConfig(BaseModel):
    """前置阶段配置：仅 process + dataset，用于如 adapt_rotation stage1 等先验阶段。"""
    process: AutoProcessorConfigList = Field(default_factory=list, description="该阶段处理器列表")
    dataset: Optional[str] = Field(default=None, description="该阶段数据集名称，不提供则使用 spec.dataset")


class ModelslimV1ServiceConfig(BaseModel):
    runner: RunnerType = RunnerType.AUTO
    prior: List[PriorStageConfig] = Field(default_factory=list, description="前置阶段列表，每阶段含 process 与 dataset")
    process: AutoProcessorConfigList = Field(default_factory=list)
    save: AutoSaverConfigList = Field(default_factory=list)
    dataset: str = Field(default='mix_calib.jsonl')


class ModelslimV1QuantConfig(BaseQuantConfig):
    spec: ModelslimV1ServiceConfig  # quantization config specification

    @classmethod
    def from_base(cls, quant_config: BaseQuantConfig) -> Self:
        return cls(
            apiversion=quant_config.apiversion,
            spec=load_specific_config(quant_config.spec),
        )


def load_specific_config(yaml_spec: object) -> ModelslimV1ServiceConfig:
    """Load specific configuration from YAML spec"""
    if isinstance(yaml_spec, ModelslimV1ServiceConfig):
        return yaml_spec
    if not isinstance(yaml_spec, dict):
        raise ValueError("task spec must be dict")
    normalized_spec = _normalize_modelslim_v1_spec(yaml_spec)
    return ModelslimV1ServiceConfig.model_validate(normalized_spec)


def _normalize_modelslim_v1_spec(yaml_spec: dict[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(yaml_spec)
    _apply_quarot_4bit_excludes(normalized)
    return normalized


def _append_exclude_patterns(process_cfg: dict[str, Any], patterns: list[str]) -> None:
    excludes = process_cfg.setdefault("exclude", [])
    for pattern in patterns:
        if pattern not in excludes:
            excludes.append(pattern)


def _collect_quarot_4bit_exclude_patterns(yaml_spec: dict[str, Any]) -> list[str]:
    patterns: list[str] = []
    for process_cfg in yaml_spec.get("process", []):
        if process_cfg.get("type") != "quarot":
            continue
        if process_cfg.get("quantize_attention") is False:
            patterns.extend(_QUAROT_QKV_4BIT_PATTERNS)
            patterns.extend(_QUAROT_ATTENTION_4BIT_PATTERNS)
        if process_cfg.get("quantize_qkv") is False:
            patterns.extend(_QUAROT_QKV_4BIT_PATTERNS)
        patterns.extend(process_cfg.get("disable_4bit_patterns", []))
    return list(dict.fromkeys(patterns))


def _apply_quarot_4bit_excludes(yaml_spec: dict[str, Any]) -> None:
    patterns = _collect_quarot_4bit_exclude_patterns(yaml_spec)
    if not patterns:
        return

    for process_cfg in yaml_spec.get("process", []):
        process_type = process_cfg.get("type")
        if process_type == "linear_quant":
            _append_exclude_patterns(process_cfg, patterns)
        elif process_type == "autoround_quant":
            for strategy_cfg in process_cfg.get("strategies", []):
                _append_exclude_patterns(strategy_cfg, patterns)
