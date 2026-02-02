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
from typing import List, Dict, Any, Optional

import yaml

from msmodelslim.core.quant_service.modelslim_v1.quant_config import ModelslimV1ServiceConfig
from msmodelslim.core.quant_service.modelslim_v1.save import AscendV1Config
from msmodelslim.processor.base import AutoProcessorConfigList
from msmodelslim.processor.quant.linear import LinearProcessorConfig
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger

from msmodelslim.core.tune_strategy.config_initializer.base import (
    BaseInitialConfigGenerator,
    StructureConfig
)


class ExpertExperienceConfig:
    """专家经验配置加载器
    
    负责加载和访问专家经验配置文件。
    提供统一的配置访问接口。
    """
    
    _CONFIG = None
    
    def __init__(self):
        if ExpertExperienceConfig._CONFIG is None:
            config_path = Path(__file__).parent / "expert_experience.yaml"
            with open(config_path, 'r', encoding='utf-8') as f:
                ExpertExperienceConfig._CONFIG = yaml.safe_load(f)
    
    @property
    def supported_quant_types(self) -> List[str]:
        """获取支持的量化类型"""
        return ExpertExperienceConfig._CONFIG.get("supported_quant_types", ["w8a8", "w4a8"])
    
    def get_qconfig(self, quant_type: str, structure_type: str) -> Optional[Dict[str, Any]]:
        """获取结构类型对应的量化配置
        
        Args:
            quant_type: 量化类型，例如 "w8a8"
            structure_type: 结构类型，例如 "MHA", "GQA", "FFN"
            
        Returns:
            量化配置字典，如果结构类型需要跳过量化则返回None
        """
        mapping = ExpertExperienceConfig._CONFIG.get("quantization_mapping", {}).get(quant_type, {})
        template_name = mapping.get("structure_qconfig_mapping", {}).get(structure_type)
        
        if template_name is None:
            return None
        
        return ExpertExperienceConfig._CONFIG.get("quantization_configs", {}).get(template_name)
    
    def get_anti_outlier_strategies(self, quant_type: str) -> List[Dict[str, Any]]:
        """获取离群值抑制策略配置列表，按推荐优先级从高到低排序
        
        Args:
            quant_type: 量化类型，例如 "w8a8"
            
        Returns:
            离群值抑制策略配置列表
        """
        mapping = ExpertExperienceConfig._CONFIG.get("quantization_mapping", {}).get(quant_type, {})
        template_names = mapping.get("anti_outlier_strategies", [])
        
        strategies = ExpertExperienceConfig._CONFIG.get("anti_outlier_strategies", {})
        return [strategies.get(name) for name in template_names if strategies.get(name) is not None]


class ExpertExperienceInitialConfigGenerator(BaseInitialConfigGenerator):
    """基于专家经验的初始配置生成器实现"""

    def __init__(self):
        self.config = ExpertExperienceConfig()
    
    def _validate_quant_type(self, quant_type: str) -> None:
        """验证量化类型是否支持"""
        if quant_type not in self.config.supported_quant_types:
            raise UnsupportedError(
                f"Unsupported quant_type: {quant_type}. "
                f"Supported types: {self.config.supported_quant_types}"
            )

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
        get_logger().info(
            f"Getting recommended anti_outlier_strategies with structure_configs={structure_configs}, "
            f"quant_type={quant_type}"
        )
        
        self._validate_quant_type(quant_type)
        
        # 从专家经验配置中获取策略配置列表
        strategy_configs = self.config.get_anti_outlier_strategies(quant_type)
        
        if not strategy_configs:
            raise UnsupportedError(
                f"No anti_outlier_strategies configured for quant_type {quant_type}. "
                f"Please check expert_experience.yaml configuration."
            )
        
        # 转换为策略列表格式
        return [[strategy_config] for strategy_config in strategy_configs]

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
        get_logger().info(
            f"Getting initial config with structure_configs={structure_configs}, "
            f"quant_type={quant_type}"
        )
        
        self._validate_quant_type(quant_type)
        
        # 根据结构配置创建多个 linear_quant processor
        process = []
        for structure_config in structure_configs:
            qconfig_dict = self.config.get_qconfig(quant_type, structure_config.type)
            
            if qconfig_dict is None:
                get_logger().info(f"Structure {structure_config.type} is skipped (no quantization)")
                continue
            
            if not qconfig_dict:
                raise UnsupportedError(
                    f"Quantization config not found for structure '{structure_config.type}' with quant_type '{quant_type}'. "
                    f"Please check expert_experience.yaml configuration."
                )
            
            process.append(
                LinearProcessorConfig(
                    type="linear_quant",
                    qconfig=qconfig_dict,  # Pydantic 会自动将字典转换为 LinearQConfig 对象
                    include=structure_config.include or ["*"],
                    exclude=structure_config.exclude or []
                )
            )
        
        # 如果没有结构配置或所有结构都被跳过，抛出异常
        if not process:
            raise UnsupportedError(
                f"No valid structure configs found for quant_type '{quant_type}'. "
                f"All structures were skipped or no structure_configs provided. "
                f"Please check expert_experience.yaml configuration."
            )
        
        # 创建初始化配置（不带离群值抑制策略的基本量化配置）
        initial_config = ModelslimV1ServiceConfig(
            runner="auto",
            process=process,
            save=[
                AscendV1Config(type="ascendv1_saver", part_file_size=4),
            ],
            dataset="mix_calib.jsonl"
        )
        
        return initial_config
