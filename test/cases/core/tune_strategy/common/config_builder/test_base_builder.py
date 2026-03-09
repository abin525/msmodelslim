#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Unit tests for msmodelslim.core.tune_strategy.common.config_builder.base_builder
"""
from msmodelslim.core.practice import Metadata
from msmodelslim.core.quant_service.modelslim_v1.save import AscendV1Config
from msmodelslim.core.tune_strategy.common.config_builder.base_builder import QuantizationConfigBuilder
from msmodelslim.core.tune_strategy.common.config_builder.quantization_config import (
    QuantizationConfig,
    TuningSearchSpace,
)


class ConcreteBuilder(QuantizationConfigBuilder):
    """Concrete builder for testing abstract base."""

    def build_spec_process(self, **kwargs):
        return []


class TestQuantizationConfigBuilder:
    """QuantizationConfigBuilder 基类单元测试（通过具体子类验证默认行为）"""

    def test_build_assembles_full_config(self):
        """build() 未传组件时调用各 build_*，组装完整 QuantizationConfig"""
        builder = ConcreteBuilder()
        config = builder.build()
        assert isinstance(config, QuantizationConfig)
        assert config.apiversion == QuantizationConfigBuilder.DEFAULT_APIVERSION
        assert config.metadata.config_id == "unknown"
        assert config.spec.runner == "auto"
        assert config.spec.dataset == QuantizationConfigBuilder.DEFAULT_DATASET
        assert config.spec.process == []
        assert len(config.spec.save) == 1
        assert isinstance(config.spec.save[0], AscendV1Config)
        assert getattr(config.spec.save[0], "type", None) == "ascendv1_saver"

    def test_build_with_explicit_metadata(self):
        """build() 传入 metadata 时不再调用 build_metadata"""
        builder = ConcreteBuilder()
        meta = Metadata(config_id="custom", label={"k": "v"})
        config = builder.build(metadata=meta)
        assert config.metadata.config_id == "custom"
        assert config.metadata.label == {"k": "v"}

    def test_get_tuning_search_space_returns_empty_by_default(self):
        """get_tuning_search_space 默认返回空 TuningSearchSpace"""
        builder = ConcreteBuilder()
        space = builder.get_tuning_search_space()
        assert isinstance(space, TuningSearchSpace)
        assert space.anti_outlier_strategies is None
