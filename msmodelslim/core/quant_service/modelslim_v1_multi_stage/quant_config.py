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

from pydantic import BaseModel, Field, field_validator
from typing import List, Union
from typing_extensions import Self

from msmodelslim.core.const import RunnerType
from msmodelslim.processor.base import AutoProcessorConfigList
from ..modelslim_v1.save.saver import AutoSaverConfigList
from ..interface import BaseQuantConfig


class ModelslimV1MultiStageServiceConfig(BaseModel):
    runner: RunnerType = RunnerType.AUTO
    process: List[AutoProcessorConfigList] = Field(default_factory=list)
    save: AutoSaverConfigList = Field(default_factory=list)
    # 单个 str 时所有阶段共用；多个 List[str] 时按顺序对应各阶段 [阶段0, 阶段1, ...]
    dataset: Union[str, List[str]] = Field(default='mix_calib.jsonl')
    
    @field_validator('process', mode='after')
    @classmethod
    def validate_process(cls, v: List[AutoProcessorConfigList]) -> List[AutoProcessorConfigList]:
        """Custom validator to ensure process stages are properly validated"""
        # After validation, the list should contain validated config instances
        # We just return it as-is since validate_auto_processor_config_list already handled everything
        return v


class ModelslimV1MultiStageQuantConfig(BaseQuantConfig):
    spec: ModelslimV1MultiStageServiceConfig  # quantization config specification

    @classmethod
    def from_base(cls, quant_config: BaseQuantConfig) -> Self:
        return cls(
            apiversion=quant_config.apiversion,
            spec=load_specific_config(quant_config.spec),
        )


def load_specific_config(yaml_spec: object) -> ModelslimV1MultiStageServiceConfig:
    """Load specific configuration from YAML spec"""
    if isinstance(yaml_spec, ModelslimV1MultiStageServiceConfig):
        return yaml_spec
    if not isinstance(yaml_spec, dict):
        raise ValueError("task spec must be dict")
    return ModelslimV1MultiStageServiceConfig.model_validate(yaml_spec)

