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
from pydantic import BaseModel, Field

from msmodelslim.core.quant_service.modelslim_v1.quant_config import ModelslimV1ServiceConfig
from msmodelslim.core.quant_service.modelslim_v1.save import AscendV1Config
from msmodelslim.processor.base import AutoProcessorConfig, AutoProcessorConfigList
from msmodelslim.processor.quant.linear import LinearProcessorConfig
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger


class StructureConfig(BaseModel):
    """结构配置，定义模型结构的量化配置"""
    type: str = Field(min_length=1, description="结构类型，非空，例如 'GQA', 'MoE', 'FFN'")
    include: Optional[List[str]] = Field(default=None, description="包含的模式列表，例如 ['*self_attn*']")
    exclude: Optional[List[str]] = Field(default=None, description="排除的模式列表，例如 ['*kv_b_proj', '*wq_b']")


class ExpertExperienceLoader:
    """
    专家经验配置加载器（Loader）。

    职责：仅负责从 expert_experience.yaml 加载配置并提供只读访问接口，
    不参与构建量化配置或策略列表。
    """

    _CONFIG: Optional[Dict[str, Any]] = None

    def __init__(self):
        if ExpertExperienceLoader._CONFIG is None:
            config_path = Path(__file__).parent / "expert_experience.yaml"
            with open(config_path, 'r', encoding='utf-8') as f:
                ExpertExperienceLoader._CONFIG = yaml.safe_load(f)

    def get_qconfig(self, quant_type: str, structure_type: str) -> Optional[Dict[str, Any]]:
        """获取结构类型对应的量化配置模板

        Args:
            quant_type: 量化类型，例如 "w8a8"
            structure_type: 结构类型，例如 "MHA", "GQA", "FFN"

        Returns:
            量化配置字典；若该结构配置为 "bf16" 则返回 None

        Raises:
            UnsupportedError: quant_type 或 quant_type+structure_type 组合不支持时
        """
        quantization_mapping = ExpertExperienceLoader._CONFIG.get("quantization_mapping", {})
        mapping = quantization_mapping.get(quant_type)

        if mapping is None:
            raise UnsupportedError(
                f"Unsupported quant_type: '{quant_type}'. "
                f"Supported quant_types: {list(quantization_mapping.keys())}"
            )

        structure_qconfig_mapping = mapping.get("structure_qconfig_mapping", {})
        template_name = structure_qconfig_mapping.get(structure_type)

        if template_name is None:
            supported_structures = sorted(structure_qconfig_mapping.keys())
            raise UnsupportedError(
                f"Unsupported combination: quant_type '{quant_type}' + structure '{structure_type}'. "
                f"Supported structures for quant_type '{quant_type}': {supported_structures}. "
            )

        if template_name == "bf16":
            return None

        qconfig = ExpertExperienceLoader._CONFIG.get("quantization_configs", {}).get(template_name)
        return qconfig

    def get_anti_outlier_strategy_templates(self, quant_type: str) -> List[Dict[str, Any]]:
        """获取离群值抑制策略模板列表，按推荐优先级从高到低排序。

        Args:
            quant_type: 量化类型，例如 "w8a8"

        Returns:
            策略模板字典列表

        Raises:
            UnsupportedError: quant_type 不支持或未配置策略时
        """
        quantization_mapping = ExpertExperienceLoader._CONFIG.get("quantization_mapping", {})
        mapping = quantization_mapping.get(quant_type)

        if mapping is None:
            raise UnsupportedError(
                f"Unsupported quant_type: '{quant_type}'. "
                f"Supported quant_types: {list(quantization_mapping.keys())}"
            )

        template_names = mapping.get("anti_outlier_strategies", [])

        if not template_names:
            raise UnsupportedError(
                f"No anti_outlier_strategies configured for quant_type '{quant_type}'. "
            )

        strategies = ExpertExperienceLoader._CONFIG.get("anti_outlier_strategies", {})
        return [strategies[name] for name in template_names if strategies.get(name) is not None]


class ExpertExperienceInitialConfigBuilder:
    """
    基于专家经验的初始量化配置Builder。

    根据结构配置与量化类型，使用 Loader 提供的数据构建
    """

    def __init__(self, loader: Optional[ExpertExperienceLoader] = None):
        self._loader = loader if loader is not None else ExpertExperienceLoader()

    def build_anti_outlier_strategies(
        self,
        structure_configs: List[StructureConfig],
        quant_type: str
    ) -> List[AutoProcessorConfigList]:
        """
        构建推荐的离群值抑制策略列表，按推荐优先级从高到低排序。

        Args:
            structure_configs: 结构配置列表（Builder 输入，当前仅用于与 quant_type 一致）
            quant_type: 量化类型，例如 "w8a8"

        Returns:
            离群值抑制策略列表，每项为 AutoProcessorConfigList
        """
        get_logger().info(
            "Building recommended anti_outlier_strategies with structure_configs=%s, quant_type=%s",
            structure_configs, quant_type
        )
        templates = self._loader.get_anti_outlier_strategy_templates(quant_type)
        return [[AutoProcessorConfig.model_validate(t)] for t in templates]

    def build_initial_config(
        self,
        structure_configs: List[StructureConfig],
        quant_type: str
    ) -> ModelslimV1ServiceConfig:
        """
        构建初始量化配置（不含离群值抑制策略的 process，仅 linear_quant 等基础配置）。

        Args:
            structure_configs: 结构配置列表，每个结构可对应不同 qconfig
            quant_type: 量化类型，例如 "w8a8"

        Returns:
            初始化用的 ModelslimV1ServiceConfig
        """
        get_logger().info(
            "Building initial config with structure_configs=%s, quant_type=%s",
            structure_configs, quant_type
        )

        null_structure_includes: List[str] = []
        structure_configs_with_qconfig: List[tuple] = []

        for structure_config in structure_configs:
            qconfig_dict = self._loader.get_qconfig(quant_type, structure_config.type)
            if qconfig_dict is not None:
                structure_configs_with_qconfig.append((structure_config, qconfig_dict))
            else:
                get_logger().info(
                    "Structure %s is skipped (no quantization), "
                    "its include patterns will be excluded from other linear_quant processors",
                    structure_config.type
                )
                if structure_config.include:
                    null_structure_includes.extend(structure_config.include)

        process = []
        for structure_config, qconfig_dict in structure_configs_with_qconfig:
            exclude_list = list(structure_config.exclude or [])
            if null_structure_includes:
                exclude_list.extend(null_structure_includes)
            process.append(
                LinearProcessorConfig(
                    type="linear_quant",
                    qconfig=qconfig_dict,
                    include=structure_config.include or ["*"],
                    exclude=exclude_list
                )
            )

        if not process:
            raise UnsupportedError(
                f"No valid structure configs found for quant_type '{quant_type}'. "
                "All structures were skipped or no structure_configs provided. "
                "Please check model structure configuration."
            )

        return ModelslimV1ServiceConfig(
            runner="auto",
            process=process,
            save=[AscendV1Config(type="ascendv1_saver", part_file_size=4)],
            dataset="mix_calib.jsonl"
        )
