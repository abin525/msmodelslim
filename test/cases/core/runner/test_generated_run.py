#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Copyright (c) 2026 Huawei Technologies Co.,Ltd.
msModelSlim is licensed under Mulan PSL v2.
"""

import pytest
import torch
from torch import nn
from types import SimpleNamespace
from unittest.mock import patch

from msmodelslim.core.runner.generated_run import (
    ForwardInvocation,
    GeneratedForwardBridge,
    TargetPlan,
    generated_forward_from,
    pausable_generated_forward_func,
)


class _AddBlock(nn.Module):
    def __init__(self, delta: float):
        super().__init__()
        self.delta = delta

    def forward(self, hidden):
        return hidden + self.delta


class _InputModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = _AddBlock(1.0)
        self.second = _AddBlock(2.0)

    def forward(self, hidden=None, *, value=None):
        current = hidden if hidden is not None else value
        return self.second(self.first(current))


def _plan():
    return TargetPlan(
        stage="quant",
        pause_at=_AddBlock,
        branch="text",
        wait_timeout_s=1.0,
        join_timeout_s=1.0,
    )


class TestForwardInvocation:
    def test_from_inputs_sets_kwargs_when_input_is_mapping(self):
        invocation = ForwardInvocation.from_inputs(_InputModel(), {"value": torch.tensor(1.0)})

        assert invocation.forward_args == ()
        assert torch.equal(invocation.forward_kwargs["value"], torch.tensor(1.0))

    def test_from_inputs_sets_args_when_input_is_list(self):
        invocation = ForwardInvocation.from_inputs(_InputModel(), [torch.tensor(1.0)])

        assert len(invocation.forward_args) == 1
        assert invocation.forward_kwargs == {}

    def test_from_inputs_sets_single_arg_when_input_is_tensor(self):
        invocation = ForwardInvocation.from_inputs(_InputModel(), torch.tensor(1.0))

        assert invocation.forward_args == (torch.tensor(1.0),)
        assert invocation.forward_kwargs == {}

    def test_from_inputs_raises_value_error_when_module_is_missing(self):
        with pytest.raises(ValueError, match="module"):
            ForwardInvocation.from_inputs(None, torch.tensor(1.0))


class TestGeneratedForwardBridge:
    def test_next_yields_process_request_with_identity_when_invocation_is_valid(self):
        bridge = GeneratedForwardBridge(
            ForwardInvocation.from_inputs(
                _InputModel(),
                torch.tensor(0.0),
                run_id="run-0",
                sample_id="sample-0",
            ),
            _plan(),
        )

        request = next(bridge)

        assert request.name == "first"
        assert request.run_id == "run-0"
        assert request.sample_id == "sample-0"
        assert request.stage == "quant"
        assert request.branch == "text"
        assert request.occurrence == 0
        bridge.close()

    def test_send_preserves_legacy_output_protocol_when_output_is_replaced(self):
        bridge = generated_forward_from(
            ForwardInvocation.from_inputs(_InputModel(), torch.tensor(0.0)),
            _plan(),
        )
        first = next(bridge)

        second = bridge.send(torch.tensor(10.0))

        assert first.name == "first"
        assert second.name == "second"
        assert torch.equal(second.args[0], torch.tensor(10.0))
        bridge.close()

    def test_send_runs_native_module_when_none_is_sent_by_legacy_adapter(self):
        bridge = generated_forward_from(
            ForwardInvocation.from_inputs(_InputModel(), torch.tensor(0.0)),
            _plan(),
        )
        next(bridge)

        second = bridge.send(None)

        assert torch.equal(second.args[0], torch.tensor(1.0))
        bridge.close()

    def test_throw_propagates_exception_and_closes_worker_when_consumer_fails(self):
        bridge = generated_forward_from(
            ForwardInvocation.from_inputs(_InputModel(), torch.tensor(0.0)),
            _plan(),
        )
        next(bridge)

        with pytest.raises(RuntimeError, match="consumer failed"):
            bridge.throw(RuntimeError, RuntimeError("consumer failed"))

        assert not bridge.has_live_worker

    def test_close_is_idempotent_when_called_twice_at_target(self):
        bridge = generated_forward_from(
            ForwardInvocation.from_inputs(_InputModel(), torch.tensor(0.0)),
            _plan(),
        )
        next(bridge)

        bridge.close()
        bridge.close()

        assert not bridge.has_live_worker

    def test_iter_returns_self_when_bridge_is_used_as_generator(self):
        bridge = generated_forward_from(
            ForwardInvocation.from_inputs(_InputModel(), torch.tensor(0.0)),
            _plan(),
        )

        assert iter(bridge) is bridge
        bridge.close()


class TestPausableGeneratedForwardFunc:
    def test_wrapper_yields_same_request_when_legacy_signature_is_used(self):
        generator = pausable_generated_forward_func(
            _InputModel(),
            torch.tensor(0.0),
            pause_at=_AddBlock,
            stage="quant",
            branch="text",
            wait_timeout_s=1.0,
            join_timeout_s=1.0,
        )

        request = next(generator)

        assert (request.name, request.stage, request.branch) == ("first", "quant", "text")
        generator.close()


class TestQwen3VLGeneratedForwardBridge:
    def test_generate_model_forward_returns_bridge_when_real_adapter_is_migrated(self):
        try:
            from msmodelslim.model.qwen3_vl.model_adapter import Qwen3VLModelAdapter
        except ModuleNotFoundError as error:
            pytest.skip(f"Qwen3-VL adapter dependencies missing: {error}")

        adapter = object.__new__(Qwen3VLModelAdapter)
        model = SimpleNamespace(model=nn.Identity())
        sample = {
            "input_ids": torch.tensor([[1]]),
            "attention_mask": torch.tensor([[1]]),
            "pixel_values": torch.tensor([1.0]),
            "image_grid_thw": torch.tensor([[1, 1, 1]]),
        }

        with patch.object(adapter, "_ensure_full_placeholder_layers"):
            bridge = adapter.generate_model_forward(model, [sample])

        assert isinstance(bridge, GeneratedForwardBridge)
        assert bridge.plan.stage == "process"
        assert bridge.plan.branch == "multimodal"
        assert bridge.plan.name_prefix == "model"
        bridge.close()
