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

from typing import Any, List, Optional, Annotated, Union
from pydantic import BaseModel, Field, AfterValidator, BeforeValidator
from typing_extensions import Self

from msmodelslim.core.const import RunnerType
from msmodelslim.format.registry import QuantFormatConfigList
from msmodelslim.processor.base import AutoProcessorConfigList
from msmodelslim.utils.validation.pydantic import validate_str_length
from ..interface import BaseQuantConfig


class RunnerConfig(BaseModel):
    """Runner selection and feedback policy."""

    type: RunnerType = RunnerType.AUTO
    propagate: bool = Field(
        default=True,
        description="If true, processor outputs ReplaceOutput into Run/RunGroup (error propagation).",
    )


def coerce_runner_config(value: Any) -> Any:
    """Accept legacy ``runner: layer_wise`` string/enum or ``{type, propagate}`` object."""
    if isinstance(value, RunnerConfig):
        return value
    if isinstance(value, RunnerType):
        return {"type": value, "propagate": True}
    if isinstance(value, str):
        return {"type": value, "propagate": True}
    return value


def resolve_runner_type(runner: Union[RunnerConfig, RunnerType, str, Any]) -> Optional[RunnerType]:
    """Read runner type from normalized config or legacy assignments (including test mocks).

    Unknown string values return ``None`` so callers can keep legacy defaulting.
    """
    if isinstance(runner, RunnerConfig):
        return runner.type
    if isinstance(runner, RunnerType):
        return runner
    if isinstance(runner, str):
        try:
            return RunnerType(runner)
        except ValueError:
            return None
    runner_type = getattr(runner, "type", None)
    if isinstance(runner_type, RunnerType):
        return runner_type
    if isinstance(runner_type, str):
        try:
            return RunnerType(runner_type)
        except ValueError:
            return None
    raise TypeError(f"unsupported runner value: {type(runner)!r}")


def resolve_runner_propagate(runner: Union[RunnerConfig, RunnerType, str, Any]) -> bool:
    """Read propagate flag; default True for legacy string/enum runner values."""
    if isinstance(runner, RunnerConfig):
        return bool(runner.propagate)
    if isinstance(runner, (RunnerType, str)):
        return True
    propagate = getattr(runner, "propagate", None)
    if propagate is None:
        return True
    return bool(propagate)


RunnerConfigField = Annotated[RunnerConfig, BeforeValidator(coerce_runner_config)]


class PriorStageConfig(BaseModel):
    """前置阶段配置：仅 process + dataset，用于如 adapt_rotation stage1 等先验阶段。"""

    process: AutoProcessorConfigList = Field(default_factory=list, description="该阶段处理器列表")
    dataset: Optional[Annotated[str, AfterValidator(validate_str_length(max_len=4096))]] = Field(
        default=None, description="该阶段数据集名称，不提供则使用 spec.dataset"
    )


class ModelslimV1ServiceConfig(BaseModel):
    runner: RunnerConfigField = Field(default_factory=lambda: RunnerConfig(type=RunnerType.AUTO))
    prior: List[PriorStageConfig] = Field(default_factory=list, description="前置阶段列表，每阶段含 process 与 dataset")
    process: AutoProcessorConfigList = Field(default_factory=list)
    save: QuantFormatConfigList = Field(default_factory=list)
    dataset: Annotated[str, AfterValidator(validate_str_length(max_len=4096))] = Field(
        default='mix_calib.jsonl', description="数据集名称"
    )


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
    return ModelslimV1ServiceConfig.model_validate(yaml_spec)
