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
"""

from pydantic import BaseModel, Field
from typing import List
from typing_extensions import Self

from msmodelslim.core.const import RunnerType
from msmodelslim.processor.base import AutoProcessorConfigList
from ..modelslim_v1.save.saver import AutoSaverConfigList
from ..interface import BaseQuantConfig


class StageConfig(BaseModel):
    """单阶段配置：该阶段的 process 与 dataset（new3 格式，每阶段显式绑定数据集）。"""
    process: AutoProcessorConfigList = Field(default_factory=list, description="该阶段的处理器列表")
    dataset: str = Field(default="mix_calib.jsonl", description="该阶段使用的数据集名称")


class ModelslimV1MultiStageServiceConfig(BaseModel):
    """modelslim_v1_multi_stage 服务配置（new3：spec.stage，每阶段含 process + dataset）。"""
    runner: RunnerType = RunnerType.AUTO
    stage: List[StageConfig] = Field(default_factory=list, description="多阶段列表，每阶段含 process 与 dataset")
    save: AutoSaverConfigList = Field(default_factory=list)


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

