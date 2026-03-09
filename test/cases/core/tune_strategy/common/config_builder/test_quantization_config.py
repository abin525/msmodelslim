#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Unit tests for msmodelslim.core.tune_strategy.common.config_builder.quantization_config
"""
import pytest

from msmodelslim.core.practice import Metadata
from msmodelslim.core.quant_service.modelslim_v1.quant_config import ModelslimV1ServiceConfig
from msmodelslim.core.quant_service.modelslim_v1.save import AscendV1Config
from msmodelslim.core.tune_strategy.common.config_builder.quantization_config import (
    QuantizationConfig,
    TuningSearchSpace,
)
from msmodelslim.processor.base import AutoProcessorConfigList


def _default_save():
    """ModelslimV1ServiceConfig.save 至少需要一项"""
    return [AscendV1Config(type="ascendv1_saver", part_file_size=4)]


class TestQuantizationConfig:
    """QuantizationConfig 单元测试"""

    def test_quantization_config_creation_with_required_fields(self):
        """创建 QuantizationConfig 需提供 apiversion 和 spec"""
        metadata = Metadata(config_id="test", label={})
        spec = ModelslimV1ServiceConfig(
            runner="auto",
            process=[],
            dataset="mix_calib.jsonl",
            save=_default_save(),
        )
        config = QuantizationConfig(apiversion="modelslim_v1", metadata=metadata, spec=spec)
        assert config.apiversion == "modelslim_v1"
        assert config.metadata.config_id == "test"
        assert config.spec.runner == "auto"
        assert config.spec.dataset == "mix_calib.jsonl"

    def test_quantization_config_metadata_default_factory(self):
        """metadata 未传时使用默认 Metadata"""
        spec = ModelslimV1ServiceConfig(
            runner="auto", process=[], dataset="d", save=_default_save()
        )
        config = QuantizationConfig(apiversion="v1", spec=spec)
        assert config.metadata is not None
        assert isinstance(config.metadata, Metadata)


class TestTuningSearchSpace:
    """TuningSearchSpace 单元测试"""

    def test_tuning_search_space_empty_default(self):
        """默认创建时各可选字段为 None"""
        space = TuningSearchSpace()
        assert space.anti_outlier_strategies is None
        assert space.allowed_datasets is None
        assert space.max_rollback_layers is None

    def test_tuning_search_space_with_anti_outlier_strategies(self):
        """可设置 anti_outlier_strategies（会校验为 processor 配置对象）"""
        strategies: AutoProcessorConfigList = [[{"type": "flex_smooth_quant"}]]
        space = TuningSearchSpace(anti_outlier_strategies=strategies)
        assert space.anti_outlier_strategies is not None
        assert len(space.anti_outlier_strategies) == 1
        assert len(space.anti_outlier_strategies[0]) == 1
        assert space.anti_outlier_strategies[0][0].type == "flex_smooth_quant"

    def test_tuning_search_space_with_optional_fields(self):
        """可设置 allowed_datasets、max_rollback_layers 等可选字段"""
        space = TuningSearchSpace(
            allowed_datasets=["d1.jsonl"],
            max_rollback_layers=10,
        )
        assert space.allowed_datasets == ["d1.jsonl"]
        assert space.max_rollback_layers == 10

    def test_tuning_search_space_extra_allow(self):
        """ConfigDict extra=allow 允许额外字段"""
        space = TuningSearchSpace(custom_field="value")
        assert getattr(space, "custom_field", None) == "value"
