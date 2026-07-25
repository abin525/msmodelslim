#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Copyright (c) 2026 Huawei Technologies Co.,Ltd.
msModelSlim is licensed under Mulan PSL v2.
"""

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.runner.pausable_forward import CONTINUE_FORWARD
from msmodelslim.core.runner.run import Run
from msmodelslim.core.runner.run_protocol import (
    Cancel,
    Continue,
    ReplaceOutput,
    RunCompleted,
    RunFailed,
    TargetBatch,
    TargetId,
    TargetInputs,
    TargetReached,
)


def _request(path="block", occurrence=0, stage="quant", branch="text"):
    return ProcessRequest(
        name=path,
        module=nn.Identity(),
        args=(torch.tensor(float(occurrence)),),
        kwargs={},
        stage=stage,
        branch=branch,
        occurrence=occurrence,
    )


def _feedback_generator(feedback_log):
    value = yield _request(occurrence=0)
    feedback_log.append(value)
    yield _request(occurrence=1)


class TestRun:
    def test_next_event_returns_target_reached_when_lane_yields_request(self):
        run = Run("sample-0", _feedback_generator([]), default_stage="quant")
        run.start()

        event = run.next_event()

        assert isinstance(event, TargetReached)
        assert event.lane_id == "sample-0"
        assert event.target.stage == "quant"
        assert event.target.path == "block"
        assert event.target.occurrence == 0
        assert event.target.branch == "text"
        run.close()

    def test_resume_sends_continue_sentinel_when_decision_is_continue(self):
        feedback = []
        run = Run("sample-0", _feedback_generator(feedback), default_stage="quant")
        run.start()
        run.next_event()

        run.resume(Continue())
        run.next_event()

        assert feedback == [CONTINUE_FORWARD]
        run.close()

    def test_resume_sends_none_output_when_replacement_value_is_none(self):
        feedback = []
        run = Run("sample-0", _feedback_generator(feedback), default_stage="quant")
        run.start()
        run.next_event()

        run.resume(ReplaceOutput(None))
        run.next_event()

        assert feedback == [None]
        run.close()

    def test_next_event_returns_completed_when_generator_is_exhausted(self):
        def empty_generator():
            return
            yield

        run = Run("sample-0", empty_generator(), default_stage="quant")
        run.start()

        event = run.next_event()

        assert event == RunCompleted(("sample-0",))
        run.close()

    def test_next_event_returns_failed_when_generator_raises(self):
        def failing_generator():
            raise RuntimeError("worker failed")
            yield  # pylint: disable=unreachable

        run = Run("sample-0", failing_generator(), default_stage="quant")
        run.start()

        event = run.next_event()

        assert isinstance(event, RunFailed)
        assert event.lanes == ("sample-0",)
        assert isinstance(event.cause, RuntimeError)
        run.close()

    def test_resume_cancels_lane_when_decision_is_cancel(self):
        run = Run("sample-0", _feedback_generator([]), default_stage="quant")
        run.start()
        run.next_event()

        run.resume(Cancel("stop"))

        assert run.is_terminal
        run.close()

    def test_close_is_idempotent_when_called_twice_at_target(self):
        run = Run("sample-0", _feedback_generator([]), default_stage="quant")
        run.start()
        run.next_event()

        run.close()
        run.close()

        assert run.is_closed

    def test_next_event_returns_failed_when_run_is_not_started(self):
        run = Run("sample-0", _feedback_generator([]), default_stage="quant")

        event = run.next_event()

        assert isinstance(event, RunFailed)
        assert "start" in str(event.cause)


class TestRunProtocol:
    @pytest.mark.parametrize(
        "target",
        [
            lambda: TargetId("", "block", 0),
            lambda: TargetId("quant", "", 0),
            lambda: TargetId("quant", "block", -1),
            lambda: TargetId("quant", "block", True),
            lambda: TargetId("quant", "block", 0, branch=None),
        ],
    )
    def test_target_id_raises_value_error_when_identity_field_is_invalid(self, target):
        with pytest.raises(ValueError):
            target()

    def test_target_inputs_raises_value_error_when_lanes_are_empty(self):
        with pytest.raises(ValueError, match="lanes"):
            TargetInputs(TargetId("quant", "block", 0), {})

    def test_run_completed_raises_value_error_when_lane_is_empty(self):
        with pytest.raises(ValueError, match="lanes"):
            RunCompleted(("",))

    def test_run_failed_raises_value_error_when_lanes_are_empty(self):
        with pytest.raises(ValueError, match="lanes"):
            RunFailed((), RuntimeError("failed"))

    def test_cancel_raises_value_error_when_reason_is_empty(self):
        with pytest.raises(ValueError, match="reason"):
            Cancel("")

    def test_target_batch_raises_value_error_when_events_are_empty(self):
        with pytest.raises(ValueError, match="events"):
            TargetBatch(TargetId("quant", "block", 0), nn.Identity(), ())

    def test_target_batch_raises_value_error_when_event_target_mismatches(self):
        target = TargetId("quant", "block", 0)
        event = TargetReached(
            "sample-0",
            TargetId("quant", "changed", 0),
            nn.Identity(),
            (),
            {},
        )

        with pytest.raises(ValueError, match="batch target"):
            TargetBatch(target, nn.Identity(), (event,))

    def test_target_batch_raises_value_error_when_lane_is_duplicated(self):
        target = TargetId("quant", "block", 0)
        event = TargetReached("sample-0", target, nn.Identity(), (), {})

        with pytest.raises(ValueError, match="unique"):
            TargetBatch(target, nn.Identity(), (event, event))
