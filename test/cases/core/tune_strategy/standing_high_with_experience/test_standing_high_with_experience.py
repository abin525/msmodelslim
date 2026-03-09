#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Unit tests for standing_high_with_experience: interface and strategy.
"""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from msmodelslim.core.const import DeviceType, QuantType
from msmodelslim.core.tune_strategy.common.config_builder.expert_experience import StructureConfig
from msmodelslim.core.tune_strategy.standing_high_with_experience.strategy import (
    StandingHighWithExperienceStrategy,
    StandingHighWithExperienceStrategyConfig,
    get_plugin,
)
from msmodelslim.core.tune_strategy.standing_high_with_experience.standing_high_with_experience_interface import (
    StandingHighWithExperienceInterface,
)
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError


class _MockModel(StandingHighWithExperienceInterface):
    """Mock model implementing StandingHighWithExperienceInterface."""

    @property
    def model_type(self):
        return "test"

    @property
    def model_path(self):
        return Path("/tmp/test")

    @property
    def trust_remote_code(self):
        return False

    def handle_dataset(self, dataset, device=DeviceType.NPU):
        return list(dataset) if dataset else []

    def load_model(self, device=DeviceType.NPU):
        m = MagicMock()
        m.to = MagicMock(return_value=None)
        return m


class TestStandingHighWithExperienceStrategyConfig:
    """StandingHighWithExperienceStrategyConfig 单元测试"""

    def test_config_valid_w8a8(self):
        """quant_type=w8a8 且 structure_configs 合法时校验通过"""
        cfg = StandingHighWithExperienceStrategyConfig(
            structure_configs=[StructureConfig(type="MHA", include=["*"], exclude=[])],
            quant_type=QuantType.W8A8,
        )
        assert cfg.type == "standing_high_with_experience"
        assert cfg.quant_type == QuantType.W8A8
        assert len(cfg.structure_configs) == 1
        assert cfg.structure_configs[0].type == "MHA"

    def test_config_quant_type_not_in_expert_raises(self):
        """quant_type 不在专家经验 supported_quant_types 时抛出 SchemaValidateError"""
        with pytest.raises(SchemaValidateError) as exc_info:
            StandingHighWithExperienceStrategyConfig(
                structure_configs=[StructureConfig(type="MHA", include=["*"], exclude=[])],
                quant_type=QuantType.W8A16,  # w8a16 不在 expert_experience 的 w8a8/w4a8 中
            )
        assert "quant_type" in str(exc_info.value) or "supported" in str(exc_info.value).lower()


class TestStandingHighWithExperienceStrategy:
    """StandingHighWithExperienceStrategy 单元测试"""

    def _make_config(self, structure_configs=None, quant_type=QuantType.W8A8):
        if structure_configs is None:
            structure_configs = [StructureConfig(type="MHA", include=["*"], exclude=[])]
        return StandingHighWithExperienceStrategyConfig(
            structure_configs=structure_configs,
            quant_type=quant_type,
        )

    def _make_dataset_loader(self):
        loader = MagicMock()
        loader.get_dataset_by_name = MagicMock(return_value=[])
        return loader

    def test_init_requires_standing_high_with_experience_config(self):
        """__init__ 要求 config 为 StandingHighWithExperienceStrategyConfig"""
        from msmodelslim.core.tune_strategy.interface import StrategyConfig
        wrong_cfg = MagicMock(spec=StrategyConfig)
        wrong_cfg.type = "other"
        loader = self._make_dataset_loader()
        with pytest.raises(SchemaValidateError) as exc_info:
            StandingHighWithExperienceStrategy(config=wrong_cfg, dataset_loader=loader)
        assert "StandingHighWithExperienceStrategyConfig" in str(exc_info.value)

    def test_generate_practice_model_must_implement_interface(self):
        """generate_practice 要求 model 实现 StandingHighWithExperienceInterface"""
        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        non_interface_model = MagicMock()
        gen = strategy.generate_practice(non_interface_model, device=DeviceType.NPU)
        with pytest.raises(UnsupportedError) as exc_info:
            next(gen)
        assert "StandingHighWithExperienceInterface" in str(exc_info.value)

    @patch(
        "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.StandingHighStrategy"
    )
    @patch(
        "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.StandingHighWithExperienceStrategy._filter_supported_anti_outlier_strategies"
    )
    def test_generate_practice_delegates_to_standing_high(
        self, mock_filter, mock_standing_high_cls
    ):
        """generate_practice 委托给 StandingHighStrategy 并 yield 其产出"""
        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        mock_sh = MagicMock()
        from msmodelslim.core.practice import PracticeConfig
        mock_practice = MagicMock(spec=PracticeConfig)
        mock_sh.generate_practice.return_value = iter([mock_practice])
        mock_standing_high_cls.return_value = mock_sh
        # 避免 mock 模型不实现 FlexSmoothQuant 等接口导致策略被过滤光
        mock_filter.side_effect = lambda strategies, _: strategies

        model = _MockModel()
        gen = strategy.generate_practice(model, device=DeviceType.NPU)
        out = next(gen)
        assert out is mock_practice
        mock_standing_high_cls.assert_called_once()
        mock_sh.generate_practice.assert_called_once_with(model, DeviceType.NPU)

    @patch(
        "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.StandingHighStrategy"
    )
    @patch(
        "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.StandingHighWithExperienceStrategy._filter_supported_anti_outlier_strategies"
    )
    def test_generate_practice_when_structure_configs_none_uses_default(
        self, mock_filter, mock_sh_cls
    ):
        """structure_configs 为 None 时走 auto_detect 失败后使用 _get_default_structure_configs"""
        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        strategy.config.structure_configs = None  # 模拟未提供

        mock_sh = MagicMock()
        mock_sh.generate_practice.return_value = iter([])
        mock_sh_cls.return_value = mock_sh
        mock_filter.side_effect = lambda strategies, _: strategies

        model = _MockModel()
        list(strategy.generate_practice(model, device=DeviceType.NPU))
        call_kw = mock_sh_cls.call_args[1]
        base_config = call_kw["config"]
        assert base_config.type == "standing_high"
        assert base_config.template is not None
        assert base_config.anti_outlier_strategies is not None

    @patch(
        "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.StandingHighStrategy"
    )
    @patch(
        "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.StandingHighWithExperienceStrategy._auto_detect_structure_configs"
    )
    @patch(
        "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.StandingHighWithExperienceStrategy._filter_supported_anti_outlier_strategies"
    )
    def test_generate_practice_when_auto_detect_succeeds_uses_detected(
        self, mock_filter, mock_auto_detect, mock_sh_cls
    ):
        """structure_configs 为 None 且 auto_detect 返回非空时使用检测结果"""
        detected = [StructureConfig(type="GQA", include=["*"], exclude=[])]
        mock_auto_detect.return_value = detected
        mock_filter.side_effect = lambda strategies, _: strategies
        mock_sh = MagicMock()
        mock_sh.generate_practice.return_value = iter([])
        mock_sh_cls.return_value = mock_sh

        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        strategy.config.structure_configs = None
        model = _MockModel()
        list(strategy.generate_practice(model, device=DeviceType.NPU))
        assert strategy.config.structure_configs == detected
        mock_auto_detect.assert_called_once_with(model)

    def test__generate_base_config_returns_standing_high_config(self):
        """_generate_base_config 返回 StandingHighStrategyConfig 且含 template 与 anti_outlier_strategies"""
        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        structure_configs = [StructureConfig(type="MHA", include=["*"], exclude=[])]
        # model=None 时不走 _filter_supported_anti_outlier_strategies，直接使用 builder 产出
        base = strategy._generate_base_config(config, structure_configs, model=None)
        assert base.type == "standing_high"
        assert base.template is not None
        assert base.metadata is not None
        assert base.anti_outlier_strategies is not None
        assert len(base.anti_outlier_strategies) >= 1

    def test__generate_base_config_without_model_raises_if_no_anti_outlier(self):
        """_generate_base_config 当 builder 未提供 anti_outlier_strategies 时抛出 SchemaValidateError"""
        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        structure_configs = [StructureConfig(type="MHA", include=["*"], exclude=[])]
        with patch(
            "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.ExpertExperienceConfigBuilder"
        ) as mock_builder_cls:
            mock_builder = MagicMock()
            mock_builder.build.return_value = MagicMock(spec=MagicMock, metadata=MagicMock())
            mock_builder.get_tuning_search_space.return_value = MagicMock(
                anti_outlier_strategies=None
            )
            mock_builder_cls.return_value = mock_builder
            with pytest.raises(SchemaValidateError) as exc_info:
                strategy._generate_base_config(config, structure_configs, model=None)
            assert "anti_outlier" in str(exc_info.value).lower()

    @patch(
        "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.StandingHighWithExperienceStrategy._filter_supported_anti_outlier_strategies"
    )
    def test__generate_base_config_filter_returns_empty_raises(self, mock_filter):
        """_generate_base_config 当 model 非 None 且过滤后无可用策略时抛出 SchemaValidateError"""
        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        structure_configs = [StructureConfig(type="MHA", include=["*"], exclude=[])]
        mock_filter.return_value = []  # 全部被过滤掉
        with pytest.raises(SchemaValidateError) as exc_info:
            strategy._generate_base_config(
                config, structure_configs, model=_MockModel()
            )
        assert "No supported" in str(exc_info.value) or "filtering" in str(exc_info.value).lower()

    def test__filter_supported_anti_outlier_strategies_load_model_fails_returns_all(self):
        """load_model 失败时返回全部 strategies 不过滤"""
        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        model = _MockModel()
        model.load_model = MagicMock(side_effect=RuntimeError("load failed"))
        strategies = [[{"type": "flex_smooth_quant"}]]
        filtered = strategy._filter_supported_anti_outlier_strategies(strategies, model)
        assert filtered == strategies

    @patch(
        "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.AutoSessionProcessor.from_config"
    )
    def test__filter_supported_anti_outlier_strategies_skips_unsupported(
        self, mock_from_config
    ):
        """当某策略 from_config 抛出 UnsupportedError 时跳过该组，保留其他组"""
        from msmodelslim.utils.exception import UnsupportedError as UE
        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        model = _MockModel()
        # 第一组第一个 processor 不支持，第二组支持
        mock_from_config.side_effect = [UE("not supported"), None]
        strategies = [
            [{"type": "flex_smooth_quant"}],
            [{"type": "iter_smooth"}],
        ]
        filtered = strategy._filter_supported_anti_outlier_strategies(strategies, model)
        assert len(filtered) == 1
        assert filtered[0] == strategies[1]

    def test__filter_supported_anti_outlier_strategies_to_meta_fails_returns_filtered(self):
        """loaded_model.to('meta') 异常时仍返回已过滤结果并打日志"""
        config = self._make_config()
        loader = self._make_dataset_loader()
        strategy = StandingHighWithExperienceStrategy(config=config, dataset_loader=loader)
        model = _MockModel()
        loaded = MagicMock()
        loaded.to = MagicMock(side_effect=RuntimeError("to meta failed"))
        model.load_model = MagicMock(return_value=loaded)
        with patch(
            "msmodelslim.core.tune_strategy.standing_high_with_experience.strategy.AutoSessionProcessor.from_config"
        ) as mock_from_config:
            mock_from_config.return_value = None
            strategies = [[{"type": "flex_smooth_quant"}]]
            filtered = strategy._filter_supported_anti_outlier_strategies(strategies, model)
        assert len(filtered) == 1
        assert filtered[0] == strategies[0]

    def test_get_plugin_returns_config_and_strategy_classes(self):
        """get_plugin 返回 (Config, Strategy) 元组"""
        config_cls, strategy_cls = get_plugin()
        assert config_cls is StandingHighWithExperienceStrategyConfig
        assert strategy_cls is StandingHighWithExperienceStrategy
