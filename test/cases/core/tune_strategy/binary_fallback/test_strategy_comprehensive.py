#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Binary Fallback 策略全面测试 — Mock 所有上下游依赖

Mock 范围：
  - PipelineAnalysisService（敏感层分析）→ 返回预设的 layer_scores
  - EvaluateResult（评估结果）→ 由测试用例控制 is_satisfied
  - PipelineInterface（模型适配器）→ MockModel
  - DatasetLoaderInfra → MockDatasetLoader

Generator 协议说明（关键）：
  generate_practice 的 yield 结构：
    yield _build_practice(rollback_list=[])           # 零回退
    min_k = yield from _find_satisfied_rollback_count  # 二分搜索子程序
    yield _build_practice(rollback_list=candidates[:min_k])  # 最终结果

  _find_satisfied_rollback_count 的 yield 结构：
    while min_k < max_k:
        yield _build_practice(candidates[:mid])        # 中间搜索点
    yield _build_practice(candidates[:min_k])          # 最终确认

  因此，N 个候选的 evaluations 长度：
    1 (零回退) + binary_search_yields + 1 (最终结果) = 总 yield 次数
"""

from pathlib import Path
from typing import List, Optional
from unittest.mock import MagicMock, patch

import pytest

from msmodelslim.core.const import DeviceType
from msmodelslim.core.practice import Metadata, PracticeConfig
from msmodelslim.core.quant_service.modelslim_v1.quant_config import ModelslimV1ServiceConfig
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.core.tune_strategy.binary_fallback.strategy import (  # pylint: disable=E0611
    BinaryFallbackStrategy,
    BinaryFallbackStrategyConfig,
    get_plugin,
)
from msmodelslim.core.tune_strategy.interface import EvaluateResult
from msmodelslim.format.ascendV1_format.ascendV1 import AscendV1QuantFormatConfig
from msmodelslim.ir.qal import QDType, QScope
from msmodelslim.processor.quant.linear import LinearProcessorConfig
from msmodelslim.utils.exception import SchemaValidateError, SpecError, UnsupportedError
from msmodelslim.utils.pydantic_model_path import resolve_pydantic_model_path  # pylint: disable=E0611


# ============================================================================
# Fixtures & Helpers
# ============================================================================


def _v1_spec(dataset: str = "mix_calib.jsonl") -> ModelslimV1ServiceConfig:
    return ModelslimV1ServiceConfig(
        process=[
            LinearProcessorConfig(
                type="linear_quant",
                qconfig=LinearQConfig(
                    act=QConfig(scope=QScope.PER_TENSOR, dtype=QDType.INT8, symmetric=False, method="minmax"),
                    weight=QConfig(scope=QScope.PER_CHANNEL, dtype=QDType.INT8, symmetric=True, method="minmax"),
                ),
                include=["*"],
                exclude=[],
            ),
        ],
        save=[AscendV1QuantFormatConfig(part_file_size=4)],
        dataset=dataset,
    )


def _template(config_id: str = "bf_test") -> PracticeConfig:
    return PracticeConfig(
        apiversion="modelslim_v1",
        metadata=Metadata(config_id=config_id, label={"w_bit": 8, "a_bit": 8}),
        spec=_v1_spec(),
    )


def _config(
    rollback_path: str = "spec.process.0.exclude",
    rollback_candidates: Optional[List[str]] = None,
    analysis_dataset: Optional[str] = None,
    config_id: str = "bf_test",
) -> BinaryFallbackStrategyConfig:
    return BinaryFallbackStrategyConfig(
        template=_template(config_id),
        rollback_path=rollback_path,
        rollback_candidates=rollback_candidates,
        analysis_dataset=analysis_dataset,
    )


class MockModel(PipelineInterface):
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

    def init_model(self, device=DeviceType.NPU):
        return MagicMock()

    def generate_model_visit(self, model):
        yield from ()

    def generate_model_forward(self, model, inputs):
        yield from ()

    def enable_kv_cache(self, model, need_kv_cache: bool) -> None:
        pass


def _mock_dataset_loader():
    loader = MagicMock()
    loader.get_dataset_by_name = MagicMock(return_value=[])
    return loader


def _make_strategy(
    rollback_candidates=None,
    analysis_dataset=None,
    config_id="bf_test",
) -> BinaryFallbackStrategy:
    return BinaryFallbackStrategy(
        config=_config(
            rollback_candidates=rollback_candidates,
            analysis_dataset=analysis_dataset,
            config_id=config_id,
        ),
        dataset_loader=_mock_dataset_loader(),
    )


def _run_gen(strategy, model=None, evaluations=None, default_satisfied=False):
    """
    运行 generator 并收集所有 yield 的 PracticeConfig。

    evaluations: List[bool]，每个元素对应一次 send() 的 is_satisfied。
                 如果 generator yield 的次数超过 evaluations 长度，
                 使用 default_satisfied 作为默认值。

    返回: (practices, return_value_or_exception)
    """
    if model is None:
        model = MockModel()
    if evaluations is None:
        evaluations = []

    gen = strategy.generate_practice(model, device=DeviceType.NPU)
    practices = []
    idx = 0

    try:
        p = next(gen)
        practices.append(p)

        while True:
            if idx < len(evaluations):
                satisfied = evaluations[idx]
            else:
                satisfied = default_satisfied
            idx += 1
            p = gen.send(EvaluateResult(is_satisfied=satisfied))
            practices.append(p)

    except StopIteration as e:
        return practices, e.value if e.value is not None else "StopIteration"
    except SpecError as e:
        return practices, e
    except UnsupportedError as e:
        return practices, e


def _get_exclude(practice) -> List[str]:
    return resolve_pydantic_model_path(practice, "spec.process.0.exclude")


def _count_yields(n_candidates):
    """计算 N 个候选的 generator 总 yield 次数。
    1 (零回退) + binary_search_yields + 1 (最终结果)
    binary_search_yields = 二分搜索循环次数 + 1 (最终确认)
    """
    if n_candidates == 0:
        return 1  # 只有零回退
    # 二分搜索: while min_k < max_k 的循环次数 + 1 次最终确认
    # 循环次数 ≈ ceil(log2(n))
    # 总 yield = 1 + (循环次数 + 1) + 1 = 循环次数 + 3
    import math

    loop_count = math.ceil(math.log2(n_candidates)) if n_candidates > 1 else 0
    return 1 + loop_count + 1 + 1  # zero + loop_yields + final_search + final_practice


# ============================================================================
# A. 配置校验测试
# ============================================================================


class TestConfigValidation:
    def test_valid_config(self):
        cfg = _config()
        assert cfg.type == "binary_fallback"
        assert cfg.rollback_path == "spec.process.0.exclude"

    def test_apiversion_not_v1_raises(self):
        template = PracticeConfig(
            apiversion="modelslim_v0",
            metadata=Metadata(config_id="v0"),
            spec={"calib_dataset": "mix_calib.jsonl"},
        )
        with pytest.raises(SchemaValidateError, match="modelslim_v1"):
            BinaryFallbackStrategyConfig(template=template, rollback_path="spec.process.0.exclude")

    def test_rollback_path_not_list_raises(self):
        with pytest.raises(SchemaValidateError, match="list"):
            _config(rollback_path="metadata.config_id")

    def test_rollback_path_empty_raises(self):
        with pytest.raises(SchemaValidateError):
            _config(rollback_path="")

    def test_rollback_path_missing_segment_raises(self):
        with pytest.raises(SchemaValidateError):
            _config(rollback_path="spec.nonexistent.field")

    def test_rollback_path_index_out_of_range_raises(self):
        with pytest.raises(SchemaValidateError):
            _config(rollback_path="spec.process.999.exclude")

    def test_analysis_dataset_override(self):
        cfg = _config(analysis_dataset="custom.jsonl")
        strategy = BinaryFallbackStrategy(config=cfg, dataset_loader=_mock_dataset_loader())
        assert strategy._analysis_dataset_name() == "custom.jsonl"

    def test_analysis_dataset_default_from_spec(self):
        cfg = _config()
        strategy = BinaryFallbackStrategy(config=cfg, dataset_loader=_mock_dataset_loader())
        assert strategy._analysis_dataset_name() == "mix_calib.jsonl"

    def test_get_plugin_returns_correct_classes(self):
        config_cls, strategy_cls = get_plugin()
        assert config_cls is BinaryFallbackStrategyConfig
        assert strategy_cls is BinaryFallbackStrategy


# ============================================================================
# B. 零回退场景
# ============================================================================


class TestZeroRollback:
    def test_zero_rollback_satisfied_stops_immediately(self):
        """零回退满足 → generator 结束，只 yield 零回退配置。"""
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        # 零回退 yield + send(True) → return
        practices, result = _run_gen(strategy, evaluations=[True])
        assert len(practices) == 1
        assert _get_exclude(practices[0]) == []
        # return value is None (generator falls off end)  # return min_k=1 from _find_satisfied_rollback_count

    def test_zero_rollback_config_id_is_counter_0(self):
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        practices, _ = _run_gen(strategy, evaluations=[True])
        assert practices[0].metadata.config_id == "bf_test_0"

    def test_zero_rollback_not_satisfied_no_candidates_raises(self):
        """零回退不满足且无候选 → SpecError。"""
        strategy = _make_strategy(rollback_candidates=[])
        with patch.object(strategy, "_run_sensitive_layer_analysis"):
            strategy._analysis_layer_scores = []
            practices, result = _run_gen(strategy, evaluations=[False])
        assert isinstance(result, SpecError)


# ============================================================================
# C. 二分搜索 — 用户指定候选
# ============================================================================


class TestBinarySearchUserCandidates:
    def test_single_candidate_satisfied(self):
        """1 个候选，零回退不满足，回退 1 层满足。"""
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        # yield: zero, final_search(k=1), final_practice(k=1)
        practices, result = _run_gen(strategy, evaluations=[False, True, True])
        assert len(practices) == 3
        assert _get_exclude(practices[0]) == []  # zero
        assert _get_exclude(practices[1]) == ["*layer.a.*"]  # final search
        assert _get_exclude(practices[2]) == ["*layer.a.*"]  # final practice
        # return value is None (generator falls off end)

    def test_single_candidate_not_satisfied_raises(self):
        """1 个候选，全部不满足 → SpecError。"""
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        # yield: zero, final_search(k=1) → send(False) → SpecError
        practices, result = _run_gen(strategy, evaluations=[False, False])
        assert isinstance(result, SpecError)

    def test_two_candidates_first_satisfies(self):
        """2 个候选，k=1 即满足。"""
        strategy = _make_strategy(rollback_candidates=["layer.a", "layer.b"])
        # yield: zero, search_mid(1), final_search(1), final_practice(1)
        # 但 2 候选: min=1,max=2,mid=1 → send(True) → max=1 → loop exit → final k=1
        practices, result = _run_gen(strategy, evaluations=[False, True, True, True])
        assert _get_exclude(practices[-1]) == ["*layer.a.*"]
        # return value is None (generator falls off end)

    def test_two_candidates_both_needed(self):
        """2 个候选，需要全部回退。"""
        strategy = _make_strategy(rollback_candidates=["layer.a", "layer.b"])
        # yield: zero, search_mid(1), final_search(2), final_practice(2)
        practices, result = _run_gen(strategy, evaluations=[False, False, True, True])
        assert _get_exclude(practices[-1]) == ["*layer.a.*", "*layer.b.*"]
        # return value is None (generator falls off end)

    def test_three_candidates_middle_satisfies(self):
        """3 个候选，k=2 满足。"""
        strategy = _make_strategy(rollback_candidates=["layer.a", "layer.b", "layer.c"])
        # min=1,max=3,mid=2 → send(True) → max=2,mid=1 → send(False) → min=2 → exit → final k=2
        practices, result = _run_gen(strategy, evaluations=[False, True, False, True, True])
        assert _get_exclude(practices[-1]) == ["*layer.a.*", "*layer.b.*"]
        # return value is None (generator falls off end)

    def test_three_candidates_all_needed(self):
        """3 个候选，全部需要回退。"""
        strategy = _make_strategy(rollback_candidates=["layer.a", "layer.b", "layer.c"])
        # min=1,max=3,mid=2 → send(False) → min=3 → exit → final k=3
        practices, result = _run_gen(strategy, evaluations=[False, False, True, True])
        assert _get_exclude(practices[-1]) == ["*layer.a.*", "*layer.b.*", "*layer.c.*"]
        # return value is None (generator falls off end)

    def test_five_candidates_binary_search(self):
        """5 个候选，验证二分搜索路径。"""
        candidates = [f"layer.{i}" for i in range(5)]
        strategy = _make_strategy(rollback_candidates=candidates)
        # min=1,max=5,mid=3 → send(True) → max=3,mid=2 → send(False) → min=3 → exit → final k=3
        practices, result = _run_gen(strategy, evaluations=[False, True, False, True, True])
        assert len(_get_exclude(practices[-1])) == 3
        # return value is None (generator falls off end)

    def test_ten_candidates_converges(self):
        """10 个候选，验证收敛到正确 k。"""
        candidates = [f"layer.{i}" for i in range(10)]
        strategy = _make_strategy(rollback_candidates=candidates)
        # min=1,max=10,mid=5 → send(False) → min=6,mid=8 → send(True) → max=8,mid=7 → send(True) → max=7,mid=6 → send(False) → min=7 → exit → final k=7
        practices, result = _run_gen(strategy, evaluations=[False, False, True, True, False, True, True])
        assert len(_get_exclude(practices[-1])) == 7
        # return value is None (generator falls off end)

    def test_max_rollback_still_not_satisfied_raises(self):
        """全部回退仍不满足 → SpecError。"""
        candidates = ["layer.a", "layer.b", "layer.c"]
        strategy = _make_strategy(rollback_candidates=candidates)
        # zero fail, mid=2 fail → min=3 → exit, final k=3 fail → SpecError
        practices, result = _run_gen(strategy, evaluations=[False, False, False])
        assert isinstance(result, SpecError)

    def test_config_id_increments_across_yields(self):
        """每次 yield 的 config_id 递增。"""
        strategy = _make_strategy(rollback_candidates=["layer.a"], config_id="my_cfg")
        practices, _ = _run_gen(strategy, evaluations=[False, True, True])
        assert practices[0].metadata.config_id == "my_cfg_0"
        assert practices[1].metadata.config_id == "my_cfg_1"
        assert practices[2].metadata.config_id == "my_cfg_2"


# ============================================================================
# D. 二分搜索 — 自动敏感层分析
# ============================================================================


class TestBinarySearchAutoAnalysis:
    def test_auto_analysis_with_mocked_scores(self):
        """Mock 敏感层分析返回 5 层，二分搜索找到最小回退。"""
        strategy = _make_strategy(rollback_candidates=None)
        with patch.object(strategy, "_run_sensitive_layer_analysis"):
            strategy._analysis_layer_scores = [
                {"name": f"model.layers.{i}", "score": float(100 - i)} for i in [15, 27, 3, 9, 63]
            ]
            # min=1,max=5,mid=3 → send(True) → max=3,mid=2 → send(False) → min=3 → exit → final k=3
            practices, result = _run_gen(strategy, evaluations=[False, True, False, True, True])

        # return value is None (generator falls off end)
        assert _get_exclude(practices[-1]) == ["*model.layers.15.*", "*model.layers.27.*", "*model.layers.3.*"]

    def test_auto_analysis_empty_scores_raises_spec_error(self):
        """分析返回空结果，零回退不满足 → SpecError。"""
        strategy = _make_strategy(rollback_candidates=None)
        with patch.object(strategy, "_run_sensitive_layer_analysis"):
            strategy._analysis_layer_scores = []
            practices, result = _run_gen(strategy, evaluations=[False])
        assert isinstance(result, SpecError)

    def test_auto_analysis_scores_sorted_by_mse_desc(self):
        """验证分析结果按 MSE 降序排列。"""
        strategy = _make_strategy(rollback_candidates=None)
        raw_scores = [
            {"name": "model.layers.3", "score": 100.0},
            {"name": "model.layers.15", "score": 2000.0},
            {"name": "model.layers.27", "score": 1500.0},
        ]
        strategy._analysis_layer_scores = sorted(raw_scores, key=lambda x: x.get("score", 0.0), reverse=True)
        candidates = [row["name"] for row in strategy._analysis_layer_scores if "name" in row]
        assert candidates == ["model.layers.15", "model.layers.27", "model.layers.3"]

    def test_auto_analysis_skips_entries_without_name(self):
        """分析结果中缺少 name 字段的条目被跳过。"""
        strategy = _make_strategy(rollback_candidates=None)
        strategy._analysis_layer_scores = [
            {"score": 2000.0},  # no name
            {"name": "model.layers.15", "score": 1500.0},
            {"name": "model.layers.27", "score": 800.0},
        ]
        candidates = [row["name"] for row in strategy._analysis_layer_scores if "name" in row]
        assert candidates == ["model.layers.15", "model.layers.27"]

    def test_auto_analysis_not_called_when_user_candidates_provided(self):
        """用户提供候选时，不调用分析服务。"""
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        with patch.object(strategy, "_run_sensitive_layer_analysis") as mock:
            practices, _ = _run_gen(strategy, evaluations=[True])
            mock.assert_not_called()

    def test_auto_analysis_called_when_candidates_none(self):
        """候选为 None 时，调用分析服务。"""
        strategy = _make_strategy(rollback_candidates=None)
        with patch.object(strategy, "_run_sensitive_layer_analysis") as mock:
            strategy._analysis_layer_scores = [{"name": "layer.a", "score": 100.0}]
            practices, _ = _run_gen(strategy, evaluations=[True])
            mock.assert_called_once()

    def test_non_pipeline_model_raises_unsupported(self):
        """候选为 None 且 model 未实现 PipelineInterface → UnsupportedError。"""
        strategy = _make_strategy(rollback_candidates=None)
        model = MagicMock()
        practices, result = _run_gen(strategy, model=model, evaluations=[])
        assert isinstance(result, UnsupportedError)


# ============================================================================
# E. 通配符转换
# ============================================================================


class TestWildcardConversion:
    def test_raw_name_gets_wildcard(self):
        strategy = _make_strategy(rollback_candidates=["model.layers.15"])
        practices, _ = _run_gen(strategy, evaluations=[False, True, True])
        assert _get_exclude(practices[-1]) == ["*model.layers.15.*"]

    def test_already_wildcarded_name_preserved(self):
        strategy = _make_strategy(rollback_candidates=["*model.layers.15.mlp.down_proj.*"])
        practices, _ = _run_gen(strategy, evaluations=[False, True, True])
        assert _get_exclude(practices[-1]) == ["*model.layers.15.mlp.down_proj.*"]

    def test_mixed_names(self):
        strategy = _make_strategy(
            rollback_candidates=[
                "model.layers.15",  # raw → wildcard
                "*model.layers.27.mlp.down_proj.*",  # already wildcarded
            ]
        )
        # 2 候选: zero fail, mid=1 fail → min=2 → final k=2
        practices, _ = _run_gen(strategy, evaluations=[False, False, True, True])
        assert _get_exclude(practices[-1]) == [
            "*model.layers.15.*",
            "*model.layers.27.mlp.down_proj.*",
        ]

    def test_multiple_raw_names_all_converted(self):
        strategy = _make_strategy(rollback_candidates=["model.layers.0", "model.layers.1", "model.layers.2"])
        practices, _ = _run_gen(strategy, evaluations=[False, False, True, True])
        assert _get_exclude(practices[-1]) == ["*model.layers.0.*", "*model.layers.1.*", "*model.layers.2.*"]

    def test_empty_rollback_list_stays_empty(self):
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        practices, _ = _run_gen(strategy, evaluations=[True])
        assert _get_exclude(practices[0]) == []

    def test_wildcard_in_middle_of_name_preserved(self):
        strategy = _make_strategy(rollback_candidates=["*model.layers.*.mlp.down_proj"])
        practices, _ = _run_gen(strategy, evaluations=[False, True, True])
        assert _get_exclude(practices[-1]) == ["*model.layers.*.mlp.down_proj"]


# ============================================================================
# F. 模板不可变性
# ============================================================================


class TestTemplateImmutability:
    def test_template_not_mutated_after_generate(self):
        template = _template()
        original_exclude = list(template.spec.process[0].exclude)
        strategy = BinaryFallbackStrategy(
            config=BinaryFallbackStrategyConfig(
                template=template,
                rollback_path="spec.process.0.exclude",
                rollback_candidates=["layer.a"],
            ),
            dataset_loader=_mock_dataset_loader(),
        )
        practices, _ = _run_gen(strategy, evaluations=[False, True, True])
        assert template.spec.process[0].exclude == original_exclude

    def test_multiple_practices_independent(self):
        """多次 yield 的 PracticeConfig 互相独立。"""
        strategy = _make_strategy(rollback_candidates=["layer.a", "layer.b"])
        practices, _ = _run_gen(strategy, evaluations=[False, False, True, True])
        p0_exclude = _get_exclude(practices[0])
        p1_exclude = _get_exclude(practices[1])
        assert p0_exclude != p1_exclude
        # 修改 p1 不影响 p0
        p1_extra = list(p1_exclude)
        p1_extra.append("extra")
        assert _get_exclude(practices[0]) != p1_extra


# ============================================================================
# G. Counter 行为
# ============================================================================


class TestCounterBehavior:
    def test_counter_resets_on_each_call(self):
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        practices1, _ = _run_gen(strategy, evaluations=[True])
        assert practices1[0].metadata.config_id == "bf_test_0"
        practices2, _ = _run_gen(strategy, evaluations=[True])
        assert practices2[0].metadata.config_id == "bf_test_0"

    def test_counter_increments_per_yield(self):
        strategy = _make_strategy(rollback_candidates=["layer.a"], config_id="my")
        practices, _ = _run_gen(strategy, evaluations=[False, True, True])
        for i, p in enumerate(practices):
            assert p.metadata.config_id == f"my_{i}"

    def test_counter_independent_per_strategy_instance(self):
        s1 = _make_strategy(rollback_candidates=["layer.a"], config_id="s1")
        s2 = _make_strategy(rollback_candidates=["layer.a"], config_id="s2")
        p1, _ = _run_gen(s1, evaluations=[False, True, True])
        p2, _ = _run_gen(s2, evaluations=[False, True, True])
        assert p1[0].metadata.config_id == "s1_0"
        assert p2[0].metadata.config_id == "s2_0"


# ============================================================================
# H. 边界条件
# ============================================================================


class TestEdgeCases:
    def test_hundred_candidates_binary_search_converges(self):
        """100 个候选，验证二分搜索正确收敛到某个 k。"""
        candidates = [f"layer.{i}" for i in range(100)]
        strategy = _make_strategy(rollback_candidates=candidates)
        # 使用 default_satisfied=True → 搜索快速收敛到 k=1
        practices, result = _run_gen(strategy, evaluations=[False], default_satisfied=True)
        # 至少 yield 了零回退 + 搜索结果 + 最终结果
        assert len(practices) >= 3
        # 最终 exclude 非空
        assert len(_get_exclude(practices[-1])) >= 1

    def test_candidates_with_special_chars(self):
        """候选列表包含特殊字符。"""
        strategy = _make_strategy(rollback_candidates=["model.layers.0.self_attn.q_proj"])
        practices, _ = _run_gen(strategy, evaluations=[False, True, True])
        assert _get_exclude(practices[-1]) == ["*model.layers.0.self_attn.q_proj.*"]

    def test_metadata_label_preserved(self):
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        practices, _ = _run_gen(strategy, evaluations=[True])
        assert practices[0].metadata.label == {"w_bit": 8, "a_bit": 8}

    def test_metadata_score_preserved(self):
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        practices, _ = _run_gen(strategy, evaluations=[True])
        assert practices[0].metadata.score == 100.0


# ============================================================================
# I. Generator 协议细节
# ============================================================================


class TestGeneratorProtocol:
    def test_generator_returns_on_zero_satisfied(self):
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        gen = strategy.generate_practice(MockModel(), device=DeviceType.NPU)
        p = next(gen)
        assert _get_exclude(p) == []
        with pytest.raises(StopIteration):
            gen.send(EvaluateResult(is_satisfied=True))

    def test_generator_yields_practice_then_waits_for_send(self):
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        gen = strategy.generate_practice(MockModel(), device=DeviceType.NPU)
        p = next(gen)
        assert isinstance(p, PracticeConfig)
        p2 = gen.send(EvaluateResult(is_satisfied=False))
        assert isinstance(p2, PracticeConfig)

    def test_find_satisfied_rollback_count_returns_int(self):
        """_find_satisfied_rollback_count 通过 yield from 返回 int。
        注意：generate_practice 没有显式 return，所以 StopIteration.value 为 None。
        """
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        gen = strategy.generate_practice(MockModel(), device=DeviceType.NPU)
        next(gen)  # zero
        gen.send(EvaluateResult(is_satisfied=False))  # final search k=1
        gen.send(EvaluateResult(is_satisfied=True))  # confirm
        with pytest.raises(StopIteration):
            gen.send(EvaluateResult(is_satisfied=True))  # final practice → return


# ============================================================================
# J. 综合场景
# ============================================================================


class TestCombinedScenarios:
    def test_full_flow_auto_analysis_5_layers(self):
        """完整流程：自动分析 5 层 → 二分搜索 → 找到最小回退。"""
        strategy = _make_strategy(rollback_candidates=None)
        strategy._analysis_layer_scores = [
            {"name": f"model.layers.{i}", "score": float(100 - i)} for i in [15, 27, 3, 9, 63]
        ]
        with patch.object(strategy, "_run_sensitive_layer_analysis"):
            # min=1,max=5,mid=3 → sat → max=3,mid=2 → not → min=3 → exit → final k=3
            practices, result = _run_gen(strategy, evaluations=[False, True, False, True, True])

        # return value is None (generator falls off end)
        final_exclude = _get_exclude(practices[-1])
        assert len(final_exclude) == 3
        assert all("*" in name for name in final_exclude)

    def test_full_flow_user_candidates_mixed_wildcards(self):
        """完整流程：用户候选含混合通配符格式。"""
        strategy = _make_strategy(
            rollback_candidates=[
                "model.layers.15",  # raw
                "*model.layers.27.mlp.down_proj.*",  # wildcarded
                "model.layers.3",  # raw
            ]
        )
        # min=1,max=3,mid=2 → not → min=3 → exit → final k=3
        practices, result = _run_gen(strategy, evaluations=[False, False, True, True])
        # return value is None (generator falls off end)
        final_exclude = _get_exclude(practices[-1])
        assert final_exclude == [
            "*model.layers.15.*",
            "*model.layers.27.mlp.down_proj.*",
            "*model.layers.3.*",
        ]

    def test_immediate_satisfaction_no_waste(self):
        """零回退即满足时，不执行任何额外操作。"""
        strategy = _make_strategy(rollback_candidates=["layer.a"])
        with patch.object(strategy, "_run_sensitive_layer_analysis") as mock:
            practices, result = _run_gen(strategy, evaluations=[True])
            mock.assert_not_called()
        assert len(practices) == 1

    def test_spec_error_with_maximum_rollback(self):
        """全部回退仍不满足时抛出 SpecError。"""
        candidates = [f"layer.{i}" for i in range(5)]
        strategy = _make_strategy(rollback_candidates=candidates)
        # zero fail, mid=3 fail → min=4 → exit, final k=4 fail → SpecError
        practices, result = _run_gen(strategy, evaluations=[False, False, False])
        assert isinstance(result, SpecError)
