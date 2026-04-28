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
from dataclasses import field
from enum import Enum
from typing import Annotated, Dict, List, Optional, Any

from pydantic import Field, BaseModel, AfterValidator, ConfigDict

from msmodelslim.core.quant_service.interface import BaseQuantConfig
from msmodelslim.utils.validation.pydantic import validate_str_length, greater_than_zero, in_range


class ScenarioTagMatch(str, Enum):
    """
    Scenario tag match result for practice selection.

    - NO_MATCH: verified scenarios are absent or none matches requested tags
    - MATCH: found a scenario that contains all requested tags
    - STANDBY: there are verified scenarios, but none matches; can be used as standby config
    """

    NO_MATCH = "no_match"
    MATCH = "match"
    STANDBY = 'standby'


class LabelConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    w_bit: Optional[Annotated[int, AfterValidator(greater_than_zero)]] = None
    a_bit: Optional[Annotated[int, AfterValidator(greater_than_zero)]] = None
    is_sparse: bool = False
    kv_cache: bool = False

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


class Metadata(BaseModel):
    # ID of the quantization config, e.g., 'Qwen3-32B W8A8'
    config_id: Annotated[str, AfterValidator(validate_str_length())] = 'Unknown'
    # score of the quantization config, used to sort the quantization configs
    score: Annotated[float, AfterValidator(in_range(min_val=0))] = 100.0
    # label of the quantization config, used to filter the quantization configs.
    # e.g., # {'w_bit': 8, 'a_bit': 8, 'is_sparse': True, 'kv_cache': True}
    label: LabelConfig = Field(default_factory=LabelConfig)
    # verified model types, e.g., ['LLaMa3.1-70B', 'Qwen2.5-72B']
    verified_model_types: List[Annotated[str, AfterValidator(validate_str_length())]] = field(default_factory=list)
    # verified_tags: Dict[model_type, List[List[tags]]]
    # key: model_type; value: list of scenarios, each scenario is a list of tags (e.g. ["MindIE","Atlas_A2_Inference"], ["vLLM-Ascend","Atlas_A3_Inference"])
    verified_tags: Dict[str, List[List[str]]] = Field(default_factory=dict)


class PracticeConfig(BaseQuantConfig):
    metadata: Metadata = Field(default_factory=Metadata) # metadata of the quantization config

    def extract_quant_config(self) -> BaseQuantConfig:
        return self

    def matches_scenario_tags(self, model_type: str, scenario_tags: Optional[List[str]]) -> ScenarioTagMatch:
        """
        Match scenario tags against verified tags for a model.

        Returns:
            - ScenarioTagMatch.NO_MATCH: no verified scenarios are available for this model_type.
            - ScenarioTagMatch.MATCH: at least one verified scenario contains all requested scenario_tags.
            - ScenarioTagMatch.STANDBY: verified scenarios exist, but none match requested tags.
        """
        model_scenario = getattr(self.metadata, 'verified_tags', None) or {}
        scenarios = model_scenario.get(model_type, [])
        if not scenarios:
            return ScenarioTagMatch.NO_MATCH
        if not scenario_tags:
            return ScenarioTagMatch.MATCH
            
        user_lower = [t.lower() for t in scenario_tags]
        for scenario_tags_list in scenarios:
            scenario_lower = [str(t).lower() for t in scenario_tags_list]
            if all(ut in scenario_lower for ut in user_lower):
                return ScenarioTagMatch.MATCH
        return ScenarioTagMatch.STANDBY
