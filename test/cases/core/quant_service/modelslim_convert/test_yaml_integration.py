#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
modelslim_convert YAML 配置集成校验
"""

from pathlib import Path

from msmodelslim.core.practice.interface import PracticeConfig
from msmodelslim.core.quant_service.modelslim_convert.config_mapper import (
    spec_to_convert_config,
)
from msmodelslim.core.quant_service.modelslim_convert.quant_config import (
    ModelslimConvertQuantConfig,
)
from msmodelslim.utils.security import yaml_safe_load


class TestYamlIntegration:
    """测试 qwen3_5_bf16_to_mxfp8.yaml 配置可被正确解析"""

    def test_practice_yaml_map_to_convert_config_when_loaded(self):
        yaml_path = (
            Path(__file__).resolve().parents[5]
            / "lab_practice/qwen3_5_moe/qwen3_5_bf16_to_mxfp8.yaml"
        )
        raw = yaml_safe_load(str(yaml_path))
        practice = PracticeConfig.model_validate(raw)
        assert practice.apiversion == "modelslim_convert"

        quant_config = ModelslimConvertQuantConfig.from_base(
            practice.extract_quant_config()
        )
        convert_cfg = spec_to_convert_config(
            quant_config.spec,
            model_path="/data/model",
            save_path="/data/out",
            model_family="qwen3_5_moe",
        )
        assert len(convert_cfg.preprocess_rules) == 1
        assert convert_cfg.preprocess_rules[0].ops[0].type == "split_fused_gate_up"
        assert len(convert_cfg.convert_rules) == 6
        assert convert_cfg.dst_format == "ascendv1"
