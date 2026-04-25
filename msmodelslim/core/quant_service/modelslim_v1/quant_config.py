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

from typing import Any, List, Optional, Union

from pydantic import BaseModel, Field, SerializeAsAny
from pydantic.functional_validators import BeforeValidator
from typing_extensions import Annotated, Self

from msmodelslim.core.const import RunnerType
from msmodelslim.format.interface import QuantFormatConfig
from msmodelslim.processor.base import AutoProcessorConfig, AutoProcessorConfigList
from ..interface import BaseQuantConfig


def validate_save_config_list(v: Any) -> List[Union[AutoProcessorConfig, QuantFormatConfig]]:
    """
    save 配置分流：
    - 旧逻辑：core/quant_service/modelslim_v1/save（如 ascendv1_saver）
    - 新逻辑：processor/save/processor + format 注册（type=save, format=...）
    """
    if not isinstance(v, list):
        raise ValueError("Expected a list of save config dicts or config objects")

    # 触发旧 saver 配置类注册（AscendV1Config / MindIEFormatConfig / distributed 等）。
    import msmodelslim.core.quant_service.modelslim_v1.save  # noqa: F401
    from msmodelslim.core.quant_service.modelslim_v1.save.saver import AutoSaverBaseConfig
    from msmodelslim.processor.save.registry import parse_save_config

    validated: List[Union[AutoProcessorConfig, QuantFormatConfig]] = []
    #breakpoint()
    for item in v:
        if isinstance(item, dict):
            if item.get("type") == "save" or "format" in item:
               #breakpoint()
                validated.append(parse_save_config(item))
            else:
                validated.append(AutoSaverBaseConfig.model_validate(item))
        elif isinstance(item, (AutoSaverBaseConfig, QuantFormatConfig)):
            validated.append(item)
        else:
            raise ValueError(f"Invalid save config item type: {type(item)}")
    #breakpoint()
    return validated


SaveConfigList = Annotated[
    List[SerializeAsAny[Union[AutoProcessorConfig, QuantFormatConfig]]],
    BeforeValidator(validate_save_config_list),
]


class PriorStageConfig(BaseModel):
    """前置阶段配置：仅 process + dataset，用于如 adapt_rotation stage1 等先验阶段。"""
    process: AutoProcessorConfigList = Field(default_factory=list, description="该阶段处理器列表")
    dataset: Optional[str] = Field(default=None, description="该阶段数据集名称，不提供则使用 spec.dataset")


class ModelslimV1ServiceConfig(BaseModel):
    runner: RunnerType = RunnerType.AUTO
    prior: List[PriorStageConfig] = Field(default_factory=list, description="前置阶段列表，每阶段含 process 与 dataset")
    process: AutoProcessorConfigList = Field(default_factory=list)
    save: SaveConfigList = Field(default_factory=list)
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
    return ModelslimV1ServiceConfig.model_validate(yaml_spec)
