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
from abc import ABC, abstractmethod
from typing import List, Optional

from msmodelslim.core.quant_service.modelslim_v1.quant_config import ModelslimV1ServiceConfig
from msmodelslim.processor.base import AutoProcessorConfigList
from pydantic import BaseModel, Field


class StructureConfig(BaseModel):
    """结构配置，定义模型结构的量化配置"""
    type: str = Field(description="结构类型，例如 'GQA', 'MOE', 'FFN'")
    include: Optional[List[str]] = Field(default=None, description="包含的模式列表，例如 ['*self_attn*']")
    exclude: Optional[List[str]] = Field(default=None, description="排除的模式列表，例如 ['*kv_b_proj', '*wq_b']")


class BaseInitialConfigGenerator(ABC):
    """初始配置生成器基类，定义对外接口"""

    @abstractmethod
    def get_recommended_anti_outlier_strategies(
        self,
        structure_configs: List[StructureConfig],
        quant_type: str
    ) -> List[AutoProcessorConfigList]:
        """
        获取推荐的离群值抑制算法列表，按推荐优先级从高到低排序
        
        Args:
            structure_configs: 结构配置列表，每个配置包含结构类型和对应的 include/exclude
            quant_type: 量化类型，例如 "w8a8"
            
        Returns:
            离群值抑制策略列表，按推荐优先级从高到低排序
        """
        ...

    @abstractmethod
    def get_initial_config(
        self,
        structure_configs: List[StructureConfig],
        quant_type: str
    ) -> ModelslimV1ServiceConfig:
        """
        获取初始化配置
        
        不带离群值抑制策略的基本量化配置
        
        Args:
            structure_configs: 结构配置列表，每个配置包含结构类型和对应的 include/exclude
            quant_type: 量化类型，例如 "w8a8"
            
        Returns:
            初始化配置对象
        """
        ...
