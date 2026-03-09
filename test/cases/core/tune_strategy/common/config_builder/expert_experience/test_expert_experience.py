#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Unit tests for msmodelslim.core.tune_strategy.common.config_builder.expert_experience
"""
import pytest

from msmodelslim.core.practice import Metadata
from msmodelslim.core.tune_strategy.common.config_builder.expert_experience.expert_experience import (
    StructureConfig,
    ExpertExperienceLoader,
    ExpertExperienceConfigBuilder,
)
from msmodelslim.utils.exception import UnsupportedError, SchemaValidateError


class TestStructureConfig:
    """StructureConfig 单元测试"""
    def test_structure_config_full(self):
        """include、exclude 可设置"""
        cfg = StructureConfig(
            type="GQA",
            include=["*self_attn*"],
            exclude=["*kv_b_proj"],
        )
        assert cfg.type == "GQA"
        assert cfg.include == ["*self_attn*"]
        assert cfg.exclude == ["*kv_b_proj"]


class TestExpertExperienceLoader:
    """ExpertExperienceLoader 单元测试（依赖真实 expert_experience.yaml）"""

    def test_get_supported_quant_types_returns_list(self):
        """get_supported_quant_types 返回支持的量化类型列表"""
        types = ExpertExperienceLoader.get_supported_quant_types()
        assert isinstance(types, list)
        assert "w8a8" in types
        assert "w4a8" in types

    def test_get_qconfig_w8a8_mha_returns_dict(self):
        """get_qconfig(w8a8, MHA) 返回量化配置字典"""
        loader = ExpertExperienceLoader()
        qconfig = loader.get_qconfig("w8a8", "MHA")
        assert qconfig is not None
        assert "act" in qconfig
        assert "weight" in qconfig

    def test_get_qconfig_bf16_returns_none(self):
        """get_qconfig 当模板为 bf16 时返回 None"""
        loader = ExpertExperienceLoader()
        # DSA 在 yaml 中映射为 bf16
        qconfig = loader.get_qconfig("w8a8", "DSA")
        assert qconfig is None

    def test_get_qconfig_unsupported_quant_type_raises(self):
        """不支持的 quant_type 抛出 UnsupportedError"""
        loader = ExpertExperienceLoader()
        with pytest.raises(UnsupportedError) as exc_info:
            loader.get_qconfig("w4a4", "MHA")
        assert "quant_type" in str(exc_info.value).lower() or "Unsupported" in str(exc_info.value)

    def test_get_qconfig_unsupported_structure_raises(self):
        """不支持的 structure_type 抛出 UnsupportedError"""
        loader = ExpertExperienceLoader()
        with pytest.raises(UnsupportedError):
            loader.get_qconfig("w8a8", "UnknownStructure")

    def test_get_anti_outlier_strategy_templates_returns_list(self):
        """get_anti_outlier_strategy_templates 返回策略模板列表"""
        loader = ExpertExperienceLoader()
        templates = loader.get_anti_outlier_strategy_templates("w8a8")
        assert isinstance(templates, list)
        assert len(templates) >= 1
        for t in templates:
            assert isinstance(t, dict)
            assert "type" in t

    def test_get_anti_outlier_strategy_templates_unsupported_quant_raises(self):
        """不支持的 quant_type 抛出 UnsupportedError"""
        loader = ExpertExperienceLoader()
        with pytest.raises(UnsupportedError):
            loader.get_anti_outlier_strategy_templates("w4a4")

class TestExpertExperienceConfigBuilder:
    """ExpertExperienceConfigBuilder 单元测试"""

    def test_build_metadata_parses_quant_type(self):
        """build_metadata 解析 w8a8/w4a8 得到对应 w_bit、a_bit"""
        builder = ExpertExperienceConfigBuilder()
        meta_w8 = builder.build_metadata(quant_type="w8a8")
        assert meta_w8.config_id == "standing_high_with_experience"
        assert meta_w8.label["w_bit"] == 8
        assert meta_w8.label["a_bit"] == 8
        assert meta_w8.label["is_sparse"] is False
        assert meta_w8.label["kv_cache"] is False
        meta_w4 = builder.build_metadata(quant_type="w4a8")
        assert meta_w4.label["w_bit"] == 4
        assert meta_w4.label["a_bit"] == 8

    def test_build_metadata_invalid_fallback_8_8(self):
        """build_metadata 解析失败时回退到 8, 8"""
        builder = ExpertExperienceConfigBuilder()
        meta = builder.build_metadata(quant_type="invalid")
        assert meta.label["w_bit"] == 8
        assert meta.label["a_bit"] == 8

    def test_build_spec_process_requires_structure_configs(self):
        """build_spec_process 缺少 structure_configs 时抛出 UnsupportedError"""
        builder = ExpertExperienceConfigBuilder()
        with pytest.raises(UnsupportedError) as exc_info:
            builder.build_spec_process()
        assert "structure_configs" in str(exc_info.value)

    def test_build_spec_process_success(self):
        """build_spec_process 根据 structure_configs 和 quant_type 生成 process"""
        builder = ExpertExperienceConfigBuilder()
        structure_configs = [StructureConfig(type="MHA", include=["*"], exclude=[])]
        process = builder.build_spec_process(
            quant_type="w8a8",
            structure_configs=structure_configs,
        )
        assert len(process) >= 1
        assert process[0].type == "linear_quant"
        assert process[0].include == ["*"]
        assert process[0].exclude == []

    def test_build_spec_process_skipped_structure_adds_to_exclude(self):
        """被跳过（bf16）的结构 include 会加入其他 linear_quant 的 exclude"""
        builder = ExpertExperienceConfigBuilder()
        structure_configs = [
            StructureConfig(type="DSA", include=["*dsa*"]),  # bf16, skipped
            StructureConfig(type="MHA", include=["*self_attn*"], exclude=[]),
        ]
        process = builder.build_spec_process(
            quant_type="w8a8",
            structure_configs=structure_configs,
        )
        assert len(process) >= 1
        assert "*dsa*" in process[0].exclude

    def test_build_spec_process_all_skipped_raises(self):
        """全部结构被跳过时抛出 UnsupportedError"""
        builder = ExpertExperienceConfigBuilder()
        structure_configs = [
            StructureConfig(type="DSA", include=["*"]),
            StructureConfig(type="SWA", include=["*"]),
        ]
        with pytest.raises(UnsupportedError) as exc_info:
            builder.build_spec_process(
                quant_type="w8a8",
                structure_configs=structure_configs,
            )
        assert "No valid structure" in str(exc_info.value) or "skipped" in str(exc_info.value).lower()

    def test_get_tuning_search_space_returns_anti_outlier_strategies(self):
        """get_tuning_search_space 返回带 anti_outlier_strategies 的 TuningSearchSpace"""
        builder = ExpertExperienceConfigBuilder()
        space = builder.get_tuning_search_space(quant_type="w8a8")
        assert space.anti_outlier_strategies is not None
        assert len(space.anti_outlier_strategies) >= 1

    def test_build_full_config(self):
        """build() 生成完整 QuantizationConfig"""
        builder = ExpertExperienceConfigBuilder()
        structure_configs = [StructureConfig(type="MHA", include=["*"], exclude=[])]
        config = builder.build(
            quant_type="w8a8",
            structure_configs=structure_configs,
        )
        assert config.apiversion == "modelslim_v1"
        assert config.metadata.config_id == "standing_high_with_experience"
        assert len(config.spec.process) >= 1
        assert config.spec.dataset == "mix_calib.jsonl"
