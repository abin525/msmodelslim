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
from pathlib import Path
from typing import Any

from msmodelslim.app.auto_tuning import TuningPlanManagerInfra, TuningPlanConfig
from msmodelslim.utils.exception import SpecError
from msmodelslim.utils.security import yaml_safe_load
from msmodelslim.utils.yaml_database import YamlDatabase


def _omit_yaml_none(data: Any, depth: int = 0, max_depth: int = 16) -> Any:
    """读取配置用：递归移除值为 None 或字符串 'None' 的键，使 Pydantic 使用字段默认值。限制深度防循环/过深。"""
    if depth >= max_depth:
        return data
    if isinstance(data, dict):
        return {k: _omit_yaml_none(v, depth + 1, max_depth) for k, v in data.items()
                if v is not None and not (isinstance(v, str) and v.strip().lower() == "none")}
    if isinstance(data, list):
        return [_omit_yaml_none(x, depth + 1, max_depth) for x in data]
    return data


class YamlTuningPlanManager(TuningPlanManagerInfra):
    def get_plan_by_id(self, plan_id: str) -> TuningPlanConfig:
        content = yaml_safe_load(plan_id)
        content = _omit_yaml_none(content)
        return TuningPlanConfig.model_validate(content)
