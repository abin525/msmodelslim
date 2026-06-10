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
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from msmodelslim.app.auto_tuning.evaluation_service_infra import EvaluateContext
from msmodelslim.core.tune_strategy import AccuracyExpectation, EvaluateAccuracy
from msmodelslim.infra.service_oriented_evaluate_service import (
    ServiceOrientedEvaluateService,
    is_demand_satisfied,
)
from msmodelslim.utils.exception import SpecError


def _expectation(dataset: str, target: str, tolerance: str) -> AccuracyExpectation:
    return AccuracyExpectation(dataset=dataset, target=Decimal(target), tolerance=Decimal(tolerance))


def _result(dataset: str, accuracy: str) -> EvaluateAccuracy:
    return EvaluateAccuracy(dataset=dataset, accuracy=Decimal(accuracy))


@pytest.mark.parametrize(
    "target,accuracy,tolerance,expected",
    [
        ("0.95", "0.94", "0.01", True),  # 边界：target - accuracy == tolerance
        ("0.95", "0.9401", "0.01", True),  # target - accuracy < tolerance
        ("0.95", "0.9399", "0.01", False),  # target - accuracy > tolerance
    ],
)
def test_is_demand_satisfied_return_expected_when_boundary_cases(
    target: str, accuracy: str, tolerance: str, expected: bool
):
    demand = [_expectation(dataset="test_dataset", target=target, tolerance=tolerance)]
    evaluate_result = [_result(dataset="test_dataset", accuracy=accuracy)]
    assert is_demand_satisfied(demand=demand, evaluate_result=evaluate_result) is expected


def test_is_demand_satisfied_return_false_when_result_missing_dataset_in_demand():
    demand = [_expectation(dataset="dataset_a", target="0.95", tolerance="0.01")]
    evaluate_result = [_result(dataset="dataset_b", accuracy="0.95")]
    assert is_demand_satisfied(demand=demand, evaluate_result=evaluate_result) is False


def test_is_demand_satisfied_raise_spec_error_when_demand_has_duplicate_dataset():
    demand = [
        _expectation(dataset="dataset_a", target="0.95", tolerance="0.01"),
        _expectation(dataset="dataset_a", target="0.96", tolerance="0.01"),
    ]
    evaluate_result = [_result(dataset="dataset_a", accuracy="0.95")]
    with pytest.raises(SpecError, match="Duplicate dataset found in demand."):
        is_demand_satisfied(demand=demand, evaluate_result=evaluate_result)


def test_is_demand_satisfied_raise_spec_error_when_result_has_duplicate_dataset():
    demand = [_expectation(dataset="dataset_a", target="0.95", tolerance="0.01")]
    evaluate_result = [
        _result(dataset="dataset_a", accuracy="0.95"),
        _result(dataset="dataset_a", accuracy="0.96"),
    ]
    with pytest.raises(SpecError, match="Duplicate dataset found in result."):
        is_demand_satisfied(demand=demand, evaluate_result=evaluate_result)


# ============================================================================
# ServiceOrientedEvaluateService.evaluate 顺序评估测试
# ============================================================================


def _make_evaluate_config(expectations, datasets_config):
    """构造 evaluate_config mock，包含 demand.expectations 和 evaluation.datasets。"""
    config = MagicMock()
    config.demand.expectations = expectations
    config.evaluation.datasets = datasets_config
    config.inference_engine = MagicMock()
    return config


def _make_context():
    return MagicMock(spec=EvaluateContext, working_dir=Path("/tmp/test_run"))


@patch("msmodelslim.infra.service_oriented_evaluate_service.AisBenchServer")
@patch("msmodelslim.infra.service_oriented_evaluate_service.VllmAscendServer")
def test_evaluate_returns_satisfied_when_single_dataset_passes(mock_vllm_cls, mock_bench_cls):
    """单数据集通过 → is_satisfied=True。"""
    mock_vllm = MagicMock()
    mock_vllm.start.return_value = True
    mock_vllm.process.process = True
    mock_vllm_cls.return_value = mock_vllm

    mock_bench = MagicMock()
    mock_bench.run.return_value = [
        EvaluateAccuracy(dataset="ds_a", accuracy=Decimal("0.95")),
    ]
    mock_bench_cls.return_value = mock_bench

    expectations = [_expectation("ds_a", "0.95", "0.01")]
    config = _make_evaluate_config(expectations, {"ds_a": MagicMock()})

    service = ServiceOrientedEvaluateService()
    result = service.evaluate(context=_make_context(), evaluate_config=config, model_path=Path("/tmp/model"))

    assert result.is_satisfied is True
    assert len(result.accuracies) == 1
    mock_bench.run.assert_called_once()


@patch("msmodelslim.infra.service_oriented_evaluate_service.AisBenchServer")
@patch("msmodelslim.infra.service_oriented_evaluate_service.VllmAscendServer")
def test_evaluate_returns_not_satisfied_when_single_dataset_fails(mock_vllm_cls, mock_bench_cls):
    """单数据集不通过 → is_satisfied=False。"""
    mock_vllm = MagicMock()
    mock_vllm.start.return_value = True
    mock_vllm.process.process = True
    mock_vllm_cls.return_value = mock_vllm

    mock_bench = MagicMock()
    mock_bench.run.return_value = [
        EvaluateAccuracy(dataset="ds_a", accuracy=Decimal("0.90")),
    ]
    mock_bench_cls.return_value = mock_bench

    expectations = [_expectation("ds_a", "0.95", "0.01")]
    config = _make_evaluate_config(expectations, {"ds_a": MagicMock()})

    service = ServiceOrientedEvaluateService()
    result = service.evaluate(context=_make_context(), evaluate_config=config, model_path=Path("/tmp/model"))

    assert result.is_satisfied is False
    assert len(result.accuracies) == 1
    assert result.accuracies[0].dataset == "ds_a"
    mock_bench.run.assert_called_once()


@patch("msmodelslim.infra.service_oriented_evaluate_service.AisBenchServer")
@patch("msmodelslim.infra.service_oriented_evaluate_service.VllmAscendServer")
def test_evaluate_stops_after_first_when_multi_dataset_first_fails(mock_vllm_cls, mock_bench_cls):
    """多数据集场景：第一个不通过 → is_demand_satisfied 返回 False，跳过后续。"""
    mock_vllm = MagicMock()
    mock_vllm.start.return_value = True
    mock_vllm.process.process = True
    mock_vllm_cls.return_value = mock_vllm

    mock_bench = MagicMock()
    mock_bench.run.return_value = [
        EvaluateAccuracy(dataset="ds_a", accuracy=Decimal("0.90")),
    ]
    mock_bench_cls.return_value = mock_bench

    expectations = [
        _expectation("ds_a", "0.95", "0.01"),
        _expectation("ds_b", "0.90", "0.01"),
    ]
    config = _make_evaluate_config(expectations, {"ds_a": MagicMock(), "ds_b": MagicMock()})

    service = ServiceOrientedEvaluateService()
    result = service.evaluate(context=_make_context(), evaluate_config=config, model_path=Path("/tmp/model"))

    assert result.is_satisfied is False
    assert len(result.accuracies) == 1
    mock_bench.run.assert_called_once()


@patch("msmodelslim.infra.service_oriented_evaluate_service.AisBenchServer")
@patch("msmodelslim.infra.service_oriented_evaluate_service.VllmAscendServer")
def test_evaluate_bencher_created_per_expectation(mock_vllm_cls, mock_bench_cls):
    """验证为每个 expectation 创建独立的 AisBenchServer，传入对应单个数据集。"""
    mock_vllm = MagicMock()
    mock_vllm.start.return_value = True
    mock_vllm.process.process = True
    mock_vllm_cls.return_value = mock_vllm

    mock_bench = MagicMock()
    mock_bench.run.return_value = [
        EvaluateAccuracy(dataset="ds_a", accuracy=Decimal("0.95")),
    ]
    mock_bench_cls.return_value = mock_bench

    expectations = [_expectation("ds_a", "0.95", "0.01")]
    config = _make_evaluate_config(expectations, {"ds_a": MagicMock()})

    service = ServiceOrientedEvaluateService()
    service.evaluate(context=_make_context(), evaluate_config=config, model_path=Path("/tmp/model"))

    # 验证 AisBenchServer 构造参数：datasets 只包含当前 expectation 的单个数据集
    mock_bench_cls.assert_called_once()
    _, kwargs = mock_bench_cls.call_args
    assert kwargs["datasets"] == ["ds_a"]


@patch("msmodelslim.infra.service_oriented_evaluate_service.AisBenchServer")
@patch("msmodelslim.infra.service_oriented_evaluate_service.VllmAscendServer")
def test_evaluate_stops_server_on_success(mock_vllm_cls, mock_bench_cls):
    """评估完成后 VLLM 服务器被正确停止。"""
    mock_vllm = MagicMock()
    mock_vllm.start.return_value = True
    mock_vllm.process.process = True
    mock_vllm_cls.return_value = mock_vllm

    mock_bench = MagicMock()
    mock_bench.run.return_value = [
        EvaluateAccuracy(dataset="ds_a", accuracy=Decimal("0.95")),
    ]
    mock_bench_cls.return_value = mock_bench

    expectations = [_expectation("ds_a", "0.95", "0.01")]
    config = _make_evaluate_config(expectations, {"ds_a": MagicMock()})

    service = ServiceOrientedEvaluateService()
    service.evaluate(context=_make_context(), evaluate_config=config, model_path=Path("/tmp/model"))

    mock_vllm.stop.assert_called_once()


@patch("msmodelslim.infra.service_oriented_evaluate_service.AisBenchServer")
@patch("msmodelslim.infra.service_oriented_evaluate_service.VllmAscendServer")
def test_evaluate_stops_server_on_failure(mock_vllm_cls, mock_bench_cls):
    """数据集不通过时 VLLM 服务器也被正确停止。"""
    mock_vllm = MagicMock()
    mock_vllm.start.return_value = True
    mock_vllm.process.process = True
    mock_vllm_cls.return_value = mock_vllm

    mock_bench = MagicMock()
    mock_bench.run.return_value = [
        EvaluateAccuracy(dataset="ds_a", accuracy=Decimal("0.90")),
    ]
    mock_bench_cls.return_value = mock_bench

    expectations = [_expectation("ds_a", "0.95", "0.01")]
    config = _make_evaluate_config(expectations, {"ds_a": MagicMock()})

    service = ServiceOrientedEvaluateService()
    service.evaluate(context=_make_context(), evaluate_config=config, model_path=Path("/tmp/model"))

    mock_vllm.stop.assert_called_once()
