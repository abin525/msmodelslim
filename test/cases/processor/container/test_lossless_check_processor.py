#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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

import gc
import json
import random
from typing import Literal

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest, ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.context import ContextManager, LocalDictContext
from msmodelslim.core.runner.generated_runner import KEY_DATA_LOADER, GeneratedRunner
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.processor.container.group import GroupProcessorConfig
from msmodelslim.processor.container.lossless_check import (
    LosslessCheckProcessor,
    LosslessCheckProcessorConfig,
    _StructureCapture,
)
from msmodelslim.processor.container.lossless_protocol import LosslessCheckTarget
from msmodelslim.utils.cache.memory import clear_cache
from msmodelslim.utils.exception import SchemaValidateError, UnexpectedError


class _RepeatedLinearModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3, bias=False)
        self.input_offset = 0.0
        self.forward_count = 0
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(3))

    def forward(self, hidden_states, *, scale=1.0, mask=None, execute=True):
        self.forward_count += 1
        if not execute:
            return {"hidden_states": hidden_states, "mask": mask}
        first = self.linear(hidden_states + self.input_offset)
        second = self.linear(hidden_states + 1.0 + self.input_offset)
        return {"hidden_states": (first, second * scale), "mask": mask}


class _StochasticLinearModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(p=0.5)
        self.linear = nn.Linear(3, 3, bias=False)
        self.forward_count = 0
        self.forward_grad_enabled = []
        self.forward_training = []
        self.raise_on_call = None
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(3))

    def forward(self, hidden_states, *, scale=1.0, mask=None, execute=True):
        del mask
        self.forward_count += 1
        self.forward_grad_enabled.append(torch.is_grad_enabled())
        self.forward_training.append((self.training, self.dropout.training))
        if not execute:
            return hidden_states
        randomized = self.dropout(hidden_states) + torch.rand_like(hidden_states) + random.random()
        if self.forward_count == self.raise_on_call:
            raise RuntimeError("stochastic forward failed")
        return self.linear(randomized) * scale


class _FakeConfig(AutoProcessorConfig):
    type: Literal["lossless_test_fake"] = "lossless_test_fake"
    label: str = "fake"
    target: bool = True
    fault: Literal[
        "none",
        "input",
        "output",
        "nonfinite",
        "infinite",
        "align",
        "prepare",
    ] = "none"
    fault_target: str = "linear"
    needs_kv_cache: bool = False
    pending_target: str = ""


class _FakeSession:
    def __init__(self, processor, request):
        self.processor = processor
        self.request = request
        target_modules = getattr(request.module, "lossless_targets", None)
        if target_modules is None:
            target_modules = {"linear": request.module.linear}
        self.targets = (
            tuple(LosslessCheckTarget(f"{request.name}.{name}", module) for name, module in target_modules.items())
            if processor.config.target
            else ()
        )

    def restore_request_datas(self, datas):
        return datas

    def process(self, request):
        self.processor.events.append(f"{self.processor.config.label}.process")
        if self.processor.config.fault == "input":
            request.module.input_offset = 0.5
        elif self.processor.config.fault == "output":
            with torch.no_grad():
                getattr(request.module, self.processor.config.fault_target).weight.add_(0.5)
        elif self.processor.config.fault == "nonfinite":
            with torch.no_grad():
                getattr(request.module, self.processor.config.fault_target).weight[0, 0] = torch.nan
        elif self.processor.config.fault == "infinite":
            with torch.no_grad():
                getattr(request.module, self.processor.config.fault_target).weight[0, 0] = torch.inf

    def align_structure_io(self, target, reference, processed):
        del target
        self.processor.events.append(f"{self.processor.config.label}.align_structure")
        if self.processor.config.fault == "align":
            raise RuntimeError("alignment failed")
        return reference, processed

    def align_request_outputs(self, reference, processed):
        self.processor.events.append(f"{self.processor.config.label}.align_request")
        return reference, processed

    def close(self):
        self.processor.events.append(f"{self.processor.config.label}.close")


@QABCRegistry.register(dispatch_key=_FakeConfig, abc_class=AutoSessionProcessor)
class _FakeProcessor(AutoSessionProcessor):
    def __init__(self, model, config, adapter=None):
        super().__init__(model)
        self.config = config
        self.adapter = adapter
        self.events = getattr(model, "lossless_events", [])
        model.lossless_events = self.events

    def prepare_lossless_check(self):
        if self.config.fault == "prepare":
            raise RuntimeError("prepare failed")

    def create_lossless_check_session(self, request):
        return _FakeSession(self, request)

    def get_pending_lossless_check_targets(self):
        return (self.config.pending_target,) if self.config.pending_target else ()

    def need_kv_cache(self):
        return self.config.needs_kv_cache


class _Adapter:
    def generate_model_forward(self, _model, _inputs):
        yield


class _AdapterWithoutForward:
    pass


class _AdapterWithDefaultForward(_AdapterWithoutForward):
    generate_model_forward = PipelineInterface.generate_model_forward


class _MultimodalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3, bias=False)
        self.input_offset = 0.0
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(3))

    def forward(self, hidden_states, *, image_features, token_ids, metadata):
        audio_features = metadata["modalities"]["audio_features"]
        combined = hidden_states + image_features + audio_features + self.input_offset
        return {
            "hidden_states": self.linear(combined),
            "token_ids": token_ids,
            "metadata": metadata,
        }


class _MultimodalAdapter(_Adapter):
    def __init__(self):
        super().__init__()
        self.handled_samples = []

    def handle_dataset(self, dataset, device=DeviceType.NPU):
        self.handled_samples.append((dataset, device))
        return [
            {
                "hidden_states": torch.tensor([sample["hidden_states"]], dtype=torch.float32),
                "image_features": torch.tensor([sample["image"]], dtype=torch.float32),
                "token_ids": torch.tensor([sample["tokens"]], dtype=torch.long),
                "metadata": {
                    "source": sample["source"],
                    "modalities": {
                        "audio_features": torch.tensor([sample["audio"]], dtype=torch.float32),
                    },
                },
            }
            for sample in dataset
        ]

    def generate_model_forward(self, model, inputs):
        yield ProcessRequest(
            "multimodal.block",
            model,
            (inputs["hidden_states"],),
            {
                "image_features": inputs["image_features"],
                "token_ids": inputs["token_ids"],
                "metadata": inputs["metadata"],
            },
        )

    def enable_kv_cache(self, _model, _need_kv_cache):
        pass


class _RecordingGeneratedRunner(GeneratedRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.units = []

    def build_process_unit(self, *args, **kwargs):
        self.units = super().build_process_unit(*args, **kwargs)
        return self.units


def _request(module, *, execute=True, name="block"):
    return BatchProcessRequest(
        name=name,
        module=module,
        datas=[
            (
                (torch.tensor([[1.0, 2.0, 3.0]]),),
                {"scale": 2.0, "mask": torch.tensor([[1, 0, 1]]), "execute": execute},
            )
        ],
        outputs=None,
    )


def _processor(model, *configs, adapter=None, patterns=None):
    if adapter is None:
        adapter = _Adapter()
    config_kwargs = {"configs": list(configs)}
    if patterns is not None:
        config_kwargs["patterns"] = patterns
    return LosslessCheckProcessor(
        model,
        LosslessCheckProcessorConfig(**config_kwargs),
        adapter,
    )


def _assert_summary_has_no_runtime_objects(value):
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_summary_has_no_runtime_objects(key)
            _assert_summary_has_no_runtime_objects(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _assert_summary_has_no_runtime_objects(item)
        return
    assert not isinstance(value, (torch.Tensor, nn.Module, _FakeSession))


def test_removed_quarot_self_check_config_is_no_longer_registered():
    with pytest.raises(SchemaValidateError, match="quarot_self_check"):
        AutoProcessorConfig.model_validate({"type": "quarot_self_check"})
    parsed = AutoProcessorConfig.model_validate({"type": "lossless_check", "configs": [{"type": "lossless_test_fake"}]})
    assert isinstance(parsed, LosslessCheckProcessorConfig)
    assert isinstance(parsed.configs[0], _FakeConfig)
    with pytest.raises(SchemaValidateError):
        LosslessCheckProcessorConfig(configs=[])


def test_rejects_child_without_lossless_protocol_and_kv_cache_child():
    model = _RepeatedLinearModule()
    with pytest.raises(SchemaValidateError, match="does not implement"):
        _processor(model, GroupProcessorConfig(type="group", configs=[]))
    with pytest.raises(SchemaValidateError, match="KV cache"):
        _processor(model, _FakeConfig(needs_kv_cache=True))


@pytest.mark.parametrize("adapter", [_AdapterWithoutForward(), _AdapterWithDefaultForward()])
def test_adapter_without_generate_model_forward_warns_skips_check_and_runs_child(mocker, adapter):
    logger = mocker.patch("msmodelslim.processor.container.lossless_check.get_logger").return_value
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig(), adapter=adapter)
    context = LocalDictContext(enable_debug=True)

    with ContextManager(context):
        processor.pre_run()
        request = _request(model)
        processor.preprocess(request)
        processor.process(request)
        processor.postprocess(request)
        processor.post_run()

    result = context["lossless_check"].state["result"]
    assert result["passed"] is None
    assert result["skipped"]
    assert result["skip_reason"] == "adapter_capability_missing"
    assert not result["anomalies"]
    assert not result["checks"]
    assert model.forward_count == 1
    logger.warning.assert_called_once_with(
        "Lossless check skipped: model adapter %s does not implement generate_model_forward; "
        "nested processors will run without input/output comparison",
        adapter.__class__.__name__,
    )


def test_multiple_processors_process_forward_and_align_reverse_order():
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig(label="first"), _FakeConfig(label="second"))
    processor.pre_run()

    processor.process(_request(model))
    processor.post_run()

    events = model.lossless_events
    assert events.index("first.process") < events.index("second.process")
    assert events.index("second.align_structure") < events.index("first.align_structure")
    assert events.index("second.align_request") < events.index("first.align_request")
    assert processor.result["passed"]


def test_no_target_runs_one_forward_without_installing_hooks():
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig(target=False))
    processor.pre_run()
    pre_hooks = len(model.linear._forward_pre_hooks)
    forward_hooks = len(model.linear._forward_hooks)

    processor.process(_request(model))
    processor.post_run()

    assert model.forward_count == 1
    assert len(model.linear._forward_pre_hooks) == pre_hooks
    assert len(model.linear._forward_hooks) == forward_hooks


def test_repeated_invocations_and_nested_io_are_compared_independently():
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig())
    processor.pre_run()

    processor.process(_request(model))
    processor.post_run()

    structure_checks = [check for check in processor.result["checks"] if check["structure"] == "block.linear"]
    assert {check["invocation"] for check in structure_checks} == {0, 1}
    assert all("metric_name" in check and "threshold" in check for check in structure_checks)
    assert any(check["path"].endswith("hidden_states[1]") for check in processor.result["checks"])


@pytest.mark.parametrize(
    ("fault", "side"),
    [("input", "input"), ("output", "output")],
)
def test_first_mismatch_is_structured_fail_fast_and_hooks_are_released(fault, side):
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig(fault=fault))
    processor.pre_run()
    pre_hooks = len(model.linear._forward_pre_hooks)
    forward_hooks = len(model.linear._forward_hooks)

    with pytest.raises(UnexpectedError, match=f"side={side}"):
        processor.process(_request(model))

    assert len(processor.result["anomalies"]) == 1
    anomaly = processor.result["anomalies"][0]
    assert anomaly["processor"] == "_FakeProcessor"
    assert anomaly["request"] == "block"
    assert anomaly["structure"] == "block.linear"
    assert anomaly["side"] == side
    assert len(model.linear._forward_pre_hooks) == pre_hooks
    assert len(model.linear._forward_hooks) == forward_hooks
    assert processor.active_capture_count == 0


def test_alignment_failure_has_distinct_reason_and_releases_sessions():
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig(fault="align"))
    processor.pre_run()

    with pytest.raises(UnexpectedError, match="alignment_error"):
        processor.process(_request(model))

    assert processor.result["anomalies"][0]["reason"] == "alignment_error"
    assert model.lossless_events[-1] == "fake.close"
    assert processor.active_capture_count == 0


@pytest.mark.parametrize("fault", ["nonfinite", "infinite"])
def test_nonfinite_processed_output_has_distinct_reason_and_is_logged_before_failure(
    mocker,
    fault,
):
    logger = mocker.patch("msmodelslim.processor.container.lossless_check.get_logger").return_value
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig(fault=fault))
    processor.pre_run()

    with pytest.raises(UnexpectedError, match="non_finite_value"):
        processor.process(_request(model))

    anomaly = processor.result["anomalies"][0]
    assert anomaly["structure"] == "block.linear"
    assert anomaly["side"] == "output"
    assert anomaly["reason"] == "non_finite_value"
    logger.error.assert_called_once()
    message_template, *message_args = logger.error.call_args.args
    message = message_template % tuple(message_args)
    assert "reason=non_finite_value" in message
    assert "structure=block.linear" in message
    assert "side=output" in message


def test_tensor_and_non_tensor_leaf_mismatch_has_distinct_reason():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())

    with pytest.raises(UnexpectedError, match="tensor_type_mismatch"):
        processor._compare_tree(
            {"value": torch.ones(1)},
            {"value": 1.0},
            request_name="block",
            structure_name="block.linear",
            side="output",
            invocation=0,
        )

    assert processor.result["anomalies"][0]["reason"] == "tensor_type_mismatch"


def test_tensor_shape_mismatch_has_distinct_reason():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())

    with pytest.raises(UnexpectedError, match="shape_mismatch"):
        processor._compare_tree(
            torch.ones(1, 3),
            torch.ones(1, 2),
            request_name="block",
            structure_name="block.linear",
            side="output",
            invocation=0,
        )

    assert processor.result["anomalies"][0]["reason"] == "shape_mismatch"


def test_tensor_device_mismatch_has_distinct_reason():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())

    with pytest.raises(UnexpectedError, match="device_mismatch"):
        processor._compare_tree(
            torch.ones(1),
            torch.ones(1, device="meta"),
            request_name="block",
            structure_name="block.linear",
            side="output",
            invocation=0,
        )

    anomaly = processor.result["anomalies"][0]
    assert anomaly["reason"] == "device_mismatch"
    assert anomaly["reference_device"] == "cpu"
    assert anomaly["processed_device"] == "meta"


def test_non_floating_tensor_dtype_mismatch_has_distinct_reason():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())

    with pytest.raises(UnexpectedError, match="dtype_mismatch"):
        processor._compare_tree(
            torch.ones(1, dtype=torch.int64),
            torch.ones(1, dtype=torch.int32),
            request_name="block",
            structure_name="block.linear",
            side="output",
            invocation=0,
        )

    assert processor.result["anomalies"][0]["reason"] == "dtype_mismatch"


def test_mixed_floating_dtype_is_rejected_before_tolerance_comparison():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())

    with pytest.raises(UnexpectedError, match="dtype_mismatch"):
        processor._compare_tree(
            torch.ones(1, dtype=torch.float16),
            torch.ones(1, dtype=torch.float32),
            request_name="block",
            structure_name="block.linear",
            side="output",
            invocation=0,
        )

    anomaly = processor.result["anomalies"][0]
    assert anomaly["reference_dtype"] == "torch.float16"
    assert anomaly["processed_dtype"] == "torch.float32"


def test_value_mismatch_log_names_metric_threshold_and_side(mocker):
    logger = mocker.patch("msmodelslim.processor.container.lossless_check.get_logger").return_value
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())

    with pytest.raises(UnexpectedError, match="value_mismatch"):
        processor._compare_tree(
            torch.zeros(4, dtype=torch.float32),
            torch.ones(4, dtype=torch.float32),
            request_name="block",
            structure_name="block.linear",
            side="input",
            invocation=0,
        )

    message_template, *message_args = logger.error.call_args.args
    message = message_template % tuple(message_args)
    assert "side=input" in message
    assert "metric_name=max_abs_diff" in message
    assert "metric_value=1.0" in message
    assert "threshold=" in message
    assert "max_relative_diff=" in message
    assert "normalized_rmse=" in message


def test_floating_comparison_reports_named_distribution_metrics():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())
    reference = torch.tensor([1.0, 2.0, 3.0])
    processed = reference + torch.tensor([1e-7, -1e-7, 0.0])

    processor._compare_tree(
        reference,
        processed,
        request_name="block",
        structure_name="block.linear",
        side="output",
        invocation=0,
    )

    check = processor.result["checks"][0]
    assert check["mean_abs_diff"] > 0
    assert check["rmse"] > 0
    assert check["reference_rms"] > 0
    assert check["processed_rms"] > 0
    assert 0 < check["normalized_rmse"] < 1


def test_distribution_tolerance_accepts_accumulated_rounding_without_hiding_the_metric():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())
    reference = torch.linspace(-1.0, 1.0, 4096)
    reference[0] = 0.0
    processed = reference + 5e-7
    processed[0] = 2e-6

    processor._compare_tree(
        reference,
        processed,
        request_name="block",
        structure_name="block.linear",
        side="output",
        invocation=0,
    )

    check = processor.result["checks"][0]
    assert check["passed"]
    assert not check["elementwise_allclose"]
    assert check["distribution_passed"]
    assert check["comparison_mode"] == "distribution"


def test_distribution_tolerance_accepts_bfloat16_accumulated_rounding():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())
    reference = torch.zeros(4096, dtype=torch.bfloat16)
    reference[1::2] = 1
    processed = reference.clone()
    processed[::2] = 0.05

    processor._compare_tree(
        reference,
        processed,
        request_name="block",
        structure_name="block.linear",
        side="output",
        invocation=0,
    )

    check = processor.result["checks"][0]
    assert check["passed"]
    assert not check["elementwise_allclose"]
    assert check["distribution_passed"]
    assert 0.04 < check["normalized_rmse"] < 0.06


def test_distribution_tolerance_accepts_float32_deep_chain_rounding():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())
    reference = torch.zeros(4096)
    reference[1::2] = 1
    processed = reference.clone()
    processed[::2] = 7e-6

    processor._compare_tree(
        reference,
        processed,
        request_name="block",
        structure_name="block.linear",
        side="output",
        invocation=0,
    )

    check = processor.result["checks"][0]
    assert check["passed"]
    assert not check["elementwise_allclose"]
    assert check["distribution_passed"]
    assert check["normalized_rmse"] < check["threshold"]["normalized_rmse"]


def test_distribution_tolerance_rejects_one_localized_material_error():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())
    reference = torch.linspace(-1.0, 1.0, 4096)
    reference[0] = 0.0
    processed = reference.clone()
    processed[0] = 0.1

    with pytest.raises(UnexpectedError, match="value_mismatch"):
        processor._compare_tree(
            reference,
            processed,
            request_name="block",
            structure_name="block.linear",
            side="output",
            invocation=0,
        )

    anomaly = processor.result["anomalies"][0]
    assert not anomaly["distribution_passed"]
    assert anomaly["comparison_mode"] == "failed"


def test_empty_floating_tensor_is_a_valid_comparison():
    processor = _processor(_RepeatedLinearModule(), _FakeConfig())

    processor._compare_tree(
        torch.empty(0, 3),
        torch.empty(0, 3),
        request_name="block",
        structure_name="block.linear",
        side="output",
        invocation=0,
    )

    check = processor.result["checks"][0]
    assert check["passed"]
    assert check["metric_value"] == 0.0
    assert check["max_relative_diff"] == 0.0
    assert check["normalized_rmse"] == 0.0


def test_context_success_summary_is_serializable_and_contains_no_runtime_objects():
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig())
    context = LocalDictContext(enable_debug=True)

    with ContextManager(context):
        processor.pre_run()
        processor.process(_request(model))
        processor.post_run()

    result = context["lossless_check"].state["result"]
    assert result["passed"]
    assert result["checked_targets"] == ["block.linear"]
    _assert_summary_has_no_runtime_objects(result)
    json.dumps(result)


def test_context_failure_summary_is_written_before_raise_and_is_serializable():
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig(fault="output"))
    context = LocalDictContext(enable_debug=True)

    with ContextManager(context):
        processor.pre_run()
        with pytest.raises(UnexpectedError, match="value_mismatch"):
            processor.process(_request(model))

    result = context["lossless_check"].state["result"]
    assert not result["passed"]
    assert result["anomalies"][0]["reason"] == "value_mismatch"
    _assert_summary_has_no_runtime_objects(result)
    json.dumps(result)


def test_context_no_target_summary_is_serializable_and_reports_zero_checks():
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig(target=False))
    context = LocalDictContext(enable_debug=True)

    with ContextManager(context):
        processor.pre_run()
        processor.process(_request(model))
        processor.post_run()

    result = context["lossless_check"].state["result"]
    assert result["passed"]
    assert not result["checked_targets"]
    assert result["total_checks"] == 0
    _assert_summary_has_no_runtime_objects(result)
    json.dumps(result)


def test_one_hundred_requests_over_twenty_rounds_release_all_hooks_and_captures():
    blocks = nn.ModuleList([_RepeatedLinearModule() for _ in range(100)])
    processor = _processor(blocks, _FakeConfig())

    for round_index in range(20):
        processor.pre_run()
        for block_index, block in enumerate(blocks):
            processor.process(_request(block, name=f"round{round_index}.block{block_index}"))
            assert processor.active_capture_count == 0
            assert not block.linear._forward_pre_hooks
            assert not block.linear._forward_hooks
        processor.post_run()
        assert processor.result["passed"]
        assert len(processor.result["checked_targets"]) == 100
        blocks.lossless_events.clear()
        gc.collect()
        runtime_objects = gc.get_objects()
        assert not any(isinstance(item, _StructureCapture) for item in runtime_objects)
        assert not any(isinstance(item, _FakeSession) for item in runtime_objects)


def test_target_not_invoked_by_adapter_request_is_skipped_not_failed():
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig())
    processor.pre_run()

    processor.process(_request(model, execute=False))
    processor.post_run()

    assert processor.result["passed"] is None
    assert processor.result["skipped_targets"] == ["block.linear"]
    assert not processor.result["anomalies"]


@pytest.mark.parametrize("execute_order", [(False, True), (True, False)])
def test_target_observed_in_any_request_is_not_reported_as_skipped(execute_order):
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig())
    processor.pre_run()

    for execute in execute_order:
        processor.process(_request(model, execute=execute))
    processor.post_run()

    assert processor.result["passed"]
    assert processor.result["checked_targets"] == ["block.linear"]
    assert not processor.result["skipped_targets"]


def test_theoretical_target_missing_from_model_has_distinct_reason():
    model = _RepeatedLinearModule()
    processor = _processor(
        model,
        _FakeConfig(target=False, pending_target="missing.structure"),
    )
    processor.pre_run()

    with pytest.raises(UnexpectedError, match="structure_not_found"):
        processor.post_run()

    assert processor.result["missing_targets"] == ["missing.structure"]
    assert processor.result["anomalies"][0]["reason"] == "structure_not_found"


def test_target_not_exposed_by_adapter_is_reported_as_skipped_not_passed(mocker):
    logger = mocker.patch("msmodelslim.processor.container.lossless_check.get_logger").return_value
    model = _RepeatedLinearModule()
    processor = _processor(
        model,
        _FakeConfig(target=False, pending_target="linear"),
    )
    processor.pre_run()

    processor.post_run()

    assert processor.result["passed"] is None
    assert processor.result["skipped"]
    assert processor.result["skip_reason"] == "target_not_observed"
    assert processor.result["skipped_targets"] == ["linear"]
    assert not processor.result["missing_targets"]
    assert not processor.result["anomalies"]
    logger.warning.assert_called_once_with(
        "Lossless check skipped targets not observed in adapter-generated requests: %s",
        ["linear"],
    )


def test_out_of_scope_theoretical_target_does_not_fail_coverage():
    model = _RepeatedLinearModule()
    processor = _processor(
        model,
        _FakeConfig(target=False, pending_target="missing.structure"),
        patterns=["block.linear"],
    )
    processor.pre_run()

    processor.post_run()

    assert processor.result["passed"]
    assert not processor.result["missing_targets"]


def test_out_of_scope_unexecuted_actual_target_does_not_fail_coverage():
    model = _RepeatedLinearModule()
    processor = _processor(
        model,
        _FakeConfig(),
        patterns=["another.*"],
    )
    processor.pre_run()

    processor.process(_request(model, execute=False))
    processor.post_run()

    assert processor.result["passed"]
    assert not processor.result["checked_targets"]
    assert model.forward_count == 1


def test_prepare_failure_is_propagated():
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig(fault="prepare"))

    with pytest.raises(RuntimeError, match="prepare failed"):
        processor.pre_run()


def test_distributed_execution_is_rejected(monkeypatch):
    model = _RepeatedLinearModule()
    processor = _processor(model, _FakeConfig())
    monkeypatch.setattr("msmodelslim.processor.container.lossless_check.dist.is_initialized", lambda: True)

    with pytest.raises(SchemaValidateError, match="distributed"):
        processor.pre_run()


def test_multimodal_dataset_is_owned_by_adapter_and_runs_without_input_guessing():
    clear_cache(KEY_DATA_LOADER)
    try:
        model = _MultimodalBlock()
        adapter = _MultimodalAdapter()
        runner = _RecordingGeneratedRunner(adapter)
        runner.add_processor(LosslessCheckProcessorConfig(configs=[_FakeConfig()]))
        for round_index in range(10):
            clear_cache(KEY_DATA_LOADER)
            offset = round_index / 100
            dataset = [
                {
                    "hidden_states": [1.0 + offset, 2.0, 3.0],
                    "image": [0.1, 0.2 + offset, 0.3],
                    "audio": [0.4, 0.5, 0.6 + offset],
                    "tokens": [11 + round_index, 12, 13],
                    "source": f"sample-{round_index}",
                }
            ]

            runner.run(model=model, calib_data=dataset, device=DeviceType.CPU)

            processor = runner.units[0].processor
            assert processor.result["passed"]
            assert adapter.handled_samples[-1] == (dataset, DeviceType.CPU)
            assert any(
                check["structure"] == "multimodal.block.linear" and check["side"] == "input"
                for check in processor.result["checks"]
            )
            assert processor.active_capture_count == 0
        assert len(adapter.handled_samples) == 10
    finally:
        clear_cache(KEY_DATA_LOADER)


def test_multimodal_generated_runner_reports_processed_input_mismatch_and_cleans_up():
    clear_cache(KEY_DATA_LOADER)
    try:
        for round_index in range(10):
            clear_cache(KEY_DATA_LOADER)
            model = _MultimodalBlock()
            adapter = _MultimodalAdapter()
            runner = _RecordingGeneratedRunner(adapter)
            runner.add_processor(LosslessCheckProcessorConfig(configs=[_FakeConfig(fault="input")]))
            offset = round_index / 100
            dataset = [
                {
                    "hidden_states": [1.0 + offset, 2.0, 3.0],
                    "image": [0.1, 0.2 + offset, 0.3],
                    "audio": [0.4, 0.5, 0.6 + offset],
                    "tokens": [11 + round_index, 12, 13],
                    "source": f"fault-sample-{round_index}",
                }
            ]

            with pytest.raises(UnexpectedError, match="multimodal.block.linear"):
                runner.run(model=model, calib_data=dataset, device=DeviceType.CPU)

            processor = runner.units[0].processor
            anomaly = processor.result["anomalies"][0]
            assert anomaly["structure"] == "multimodal.block.linear"
            assert anomaly["side"] == "input"
            assert anomaly["reason"] == "value_mismatch"
            assert processor.active_capture_count == 0
    finally:
        clear_cache(KEY_DATA_LOADER)
