#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Copyright (c) 2026 Huawei Technologies Co.,Ltd.
msModelSlim is licensed under Mulan PSL v2.
"""

import time

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.runner.generated_run import (
    ForwardInvocation,
    TargetPlan,
    generated_forward_from,
)
from msmodelslim.core.runner.pausable_forward import pausable_forward
from msmodelslim.core.runner.run import Run, RunGroup
from msmodelslim.core.runner.run_protocol import (
    Continue,
    LaneInput,
    ReplaceOutput,
    RunCompleted,
    TargetId,
    TargetInputs,
)
from msmodelslim.utils.exception import UnexpectedError


def _generator(targets, feedback=None):
    for target in targets:
        stage, path, occurrence, branch = target
        value = yield ProcessRequest(
            name=path,
            module=nn.Identity(),
            args=(torch.tensor(float(occurrence)),),
            kwargs={},
            stage=stage,
            branch=branch,
            occurrence=occurrence,
        )
        if feedback is not None:
            feedback.append(value)


def _group(target_lists):
    runs = [
        Run(f"sample-{index}", _generator(targets), default_stage="quant") for index, targets in enumerate(target_lists)
    ]
    return RunGroup("samples", runs, timeout_s=1.0)


_TARGETS = [
    ("quant", "layers.0", 0, "text"),
    ("quant", "layers.1", 0, "text"),
]


class TestRunGroup:
    @pytest.mark.parametrize(
        ("group_id", "runs", "timeout_s", "message"),
        [
            (
                "",
                [Run("sample-0", _generator([]), default_stage="quant")],
                1.0,
                "group_id",
            ),
            ("samples", [], 1.0, "runs"),
            (
                "samples",
                [Run("sample-0", _generator([]), default_stage="quant")],
                0,
                "timeout",
            ),
        ],
    )
    def test_init_raises_value_error_when_group_contract_is_invalid(
        self,
        group_id,
        runs,
        timeout_s,
        message,
    ):
        with pytest.raises(ValueError, match=message):
            RunGroup(group_id, runs, timeout_s=timeout_s)

    def test_init_raises_value_error_when_lane_identity_is_duplicated(self):
        runs = [
            Run("sample-0", _generator([]), default_stage="quant"),
            Run("sample-0", _generator([]), default_stage="quant"),
        ]

        with pytest.raises(ValueError, match="unique"):
            RunGroup("samples", runs)

    def test_start_raises_unexpected_error_when_group_is_already_started(self):
        group = _group([_TARGETS])
        group.start()

        with pytest.raises(UnexpectedError, match="already started"):
            group.start()

        group.close()

    def test_next_target_raises_unexpected_error_when_group_is_not_started(self):
        group = _group([_TARGETS])

        with pytest.raises(UnexpectedError, match="active group"):
            group.next_target()

        group.close()

    def test_next_target_raises_unexpected_error_when_current_barrier_is_not_resumed(
        self,
    ):
        group = _group([_TARGETS])
        group.start()
        group.next_target()

        with pytest.raises(UnexpectedError, match="resume"):
            group.next_target()

        group.close()

    def test_resume_raises_unexpected_error_when_group_has_no_current_target(self):
        group = _group([_TARGETS])
        group.start()

        with pytest.raises(UnexpectedError, match="no target"):
            group.resume(Continue())

        group.close()

    @pytest.mark.parametrize("lane_count", [2, 3])
    def test_next_target_returns_complete_batch_when_lanes_are_lockstep(self, lane_count):
        group = _group([_TARGETS] * lane_count)
        group.start()

        batch = group.next_target()

        assert batch.target.path == "layers.0"
        assert batch.lane_ids == tuple(f"sample-{index}" for index in range(lane_count))
        assert len(batch.inputs) == lane_count
        group.close()

    @pytest.mark.parametrize(
        ("field", "changed"),
        [
            ("stage", ("changed", "layers.0", 0, "text")),
            ("path", ("quant", "layers.changed", 0, "text")),
            ("occurrence", ("quant", "layers.0", 1, "text")),
            ("branch", ("quant", "layers.0", 0, "vision")),
        ],
    )
    def test_next_target_raises_target_drift_when_identity_field_changes(self, field, changed):
        group = _group([[_TARGETS[0]], [changed]])
        group.start()

        with pytest.raises(UnexpectedError, match=rf"field={field}.*expected=.*actual="):
            group.next_target()

        assert all(run.is_closed for run in group.runs)

    def test_next_target_raises_early_end_when_one_lane_completes_first(self):
        group = _group([[], [_TARGETS[0]]])
        group.start()

        with pytest.raises(UnexpectedError, match=r"ended before.*sample-0.*sample-1"):
            group.next_target()

        assert all(run.is_closed for run in group.runs)

    def test_next_target_raises_worker_error_when_lane_generator_fails(self):
        def failing_generator():
            raise RuntimeError("native forward failed")
            yield  # pylint: disable=unreachable

        runs = [
            Run("sample-0", _generator([_TARGETS[0]]), default_stage="quant"),
            Run("sample-1", failing_generator(), default_stage="quant"),
        ]
        group = RunGroup("samples", runs, timeout_s=1.0)
        group.start()

        with pytest.raises(UnexpectedError, match="native forward failed"):
            group.next_target()

        assert all(run.is_closed for run in group.runs)

    def test_resume_dispatches_lane_outputs_when_replacement_mapping_is_complete(self):
        feedback = [[], []]
        runs = [
            Run(
                f"sample-{index}",
                _generator(_TARGETS, feedback[index]),
                default_stage="quant",
            )
            for index in range(2)
        ]
        group = RunGroup("samples", runs, timeout_s=1.0)
        group.start()
        group.next_target()

        group.resume(ReplaceOutput({"sample-0": None, "sample-1": torch.tensor(2.0)}))
        group.next_target()

        assert feedback[0] == [None]
        assert torch.equal(feedback[1][0], torch.tensor(2.0))
        group.close()

    def test_resume_raises_lane_mismatch_when_replacement_mapping_is_incomplete(self):
        group = _group([_TARGETS, _TARGETS])
        group.start()
        group.next_target()

        with pytest.raises(UnexpectedError, match=r"replacement lanes.*sample-1"):
            group.resume(ReplaceOutput({"sample-0": torch.tensor(1.0)}))

        group.close()

    def test_next_target_returns_completed_when_all_lanes_end_together(self):
        group = _group([[_TARGETS[0]], [_TARGETS[0]]])
        group.start()
        group.next_target()
        group.resume(Continue())

        event = group.next_target()

        assert event == RunCompleted(("sample-0", "sample-1"))
        group.close()

    def test_next_target_raises_timeout_and_cleans_worker_when_pause_is_not_reached(
        self,
    ):
        class SlowModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = nn.Identity()

            def forward(self, hidden):
                time.sleep(0.05)
                return self.block(hidden)

        model = SlowModel()
        generator = pausable_forward(
            model,
            pause_at="block",
            forward_args=(torch.tensor(0.0),),
            run_id="run-timeout",
            sample_id="sample-0",
            wait_timeout_s=0.01,
            join_timeout_s=1.0,
        )
        group = RunGroup(
            "samples",
            [Run("sample-0", generator, default_stage="quant")],
            timeout_s=0.02,
        )
        group.start()

        with pytest.raises(UnexpectedError, match="timed out"):
            group.next_target()

        assert group.runs[0].is_closed
        assert not any(getattr(module, "_pausable_forward_patch_state", None) for module in model.modules())

    def test_cancel_closes_all_lanes_when_group_is_waiting(self):
        group = _group([_TARGETS, _TARGETS])
        group.start()
        group.next_target()

        group.cancel("user stop")

        assert all(run.is_closed for run in group.runs)

    def test_inject_inputs_replaces_all_lane_inputs_when_target_and_shapes_match(self):
        group = _bridge_group((0.0, 1.0))
        group.start()
        batch = group.next_target()
        saved = TargetInputs(
            batch.target,
            {
                "sample-0": LaneInput((torch.tensor(10.0),), {}),
                "sample-1": LaneInput((torch.tensor(20.0),), {}),
            },
        )

        injected = group.inject_inputs(batch, saved)

        assert torch.equal(injected.inputs["sample-0"].args[0], torch.tensor(10.0))
        assert torch.equal(injected.inputs["sample-1"].args[0], torch.tensor(20.0))
        group.close()

    def test_inject_inputs_raises_target_drift_when_saved_target_differs(self):
        group = _bridge_group((0.0, 1.0))
        group.start()
        batch = group.next_target()
        saved = TargetInputs(
            TargetId("quant", "changed", 0, "text"),
            dict(batch.inputs),
        )

        with pytest.raises(UnexpectedError, match=r"input target expected=.*actual="):
            group.inject_inputs(batch, saved)

        group.close()

    def test_inject_inputs_raises_lane_drift_when_saved_lane_is_missing(self):
        group = _bridge_group((0.0, 1.0))
        group.start()
        batch = group.next_target()
        saved = TargetInputs(
            batch.target,
            {"sample-0": batch.inputs["sample-0"]},
        )

        with pytest.raises(UnexpectedError, match=r"input lanes expected=.*sample-1"):
            group.inject_inputs(batch, saved)

        group.close()

    def test_inject_inputs_raises_shape_drift_when_saved_tensor_shape_differs(self):
        group = _bridge_group((0.0,))
        group.start()
        batch = group.next_target()
        saved = TargetInputs(
            batch.target,
            {"sample-0": LaneInput((torch.ones(2),), {})},
        )

        with pytest.raises(UnexpectedError, match=r"shape expected=.*actual="):
            group.inject_inputs(batch, saved)

        assert group.runs[0].is_closed

    def test_inject_inputs_matches_gold_downstream_when_replay_reaches_saved_target(
        self,
    ):
        gold = _bridge_group((0.0,))
        gold.start()
        gold.next_target()
        gold.resume(ReplaceOutput({"sample-0": torch.tensor(10.0)}))
        gold_second = gold.next_target()
        saved = TargetInputs(gold_second.target, dict(gold_second.inputs))
        gold.resume(Continue())
        gold_third = gold.next_target()

        replay = _bridge_group((0.0,))
        replay.start()
        replay.next_target()
        replay.resume(Continue())
        replay_second = replay.next_target()
        injected = replay.inject_inputs(replay_second, saved)
        replay.resume(Continue())
        replay_third = replay.next_target()

        assert torch.equal(injected.inputs["sample-0"].args[0], torch.tensor(10.0))
        assert torch.equal(
            replay_third.inputs["sample-0"].args[0],
            gold_third.inputs["sample-0"].args[0],
        )
        gold.close()
        replay.close()


class _ReplayBlock(nn.Module):
    def __init__(self, delta):
        super().__init__()
        self.delta = delta

    def forward(self, hidden):
        return hidden + self.delta


class _ReplayModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = _ReplayBlock(1.0)
        self.second = _ReplayBlock(2.0)
        self.third = _ReplayBlock(3.0)

    def forward(self, hidden):
        return self.third(self.second(self.first(hidden)))


def _bridge_group(values):
    model = _ReplayModel()
    runs = []
    for index, value in enumerate(values):
        bridge = generated_forward_from(
            ForwardInvocation.from_inputs(
                model,
                torch.tensor(value),
                run_id=f"run-{index}",
                sample_id=f"sample-{index}",
            ),
            TargetPlan(
                stage="quant",
                pause_at=_ReplayBlock,
                branch="text",
                wait_timeout_s=1.0,
                join_timeout_s=1.0,
            ),
        )
        runs.append(Run(f"sample-{index}", bridge, default_stage="quant"))
    return RunGroup("samples", runs, timeout_s=1.0)


class TestRunGroupHeterogeneous:
    def test_next_target_cohorts_earliest_phase_when_pipelines_diverge(self):
        # Omni-like: audio-only vs visual-only vs full, then shared layers.
        group = RunGroup(
            "omni-hetero",
            [
                Run(
                    "sample-0",
                    _generator(
                        [
                            ("process", "audio_tower", 0, "mm"),
                            ("process", "model.layers.0", 0, "mm"),
                        ]
                    ),
                    default_stage="process",
                ),
                Run(
                    "sample-1",
                    _generator(
                        [
                            ("process", "visual", 0, "mm"),
                            ("process", "model.layers.0", 0, "mm"),
                        ]
                    ),
                    default_stage="process",
                ),
                Run(
                    "sample-2",
                    _generator(
                        [
                            ("process", "audio_tower", 0, "mm"),
                            ("process", "visual", 0, "mm"),
                            ("process", "model.layers.0", 0, "mm"),
                        ]
                    ),
                    default_stage="process",
                ),
            ],
            phase_order=("audio_tower", "visual", "model.layers.*"),
        )
        group.start()

        batch0 = group.next_target()
        assert batch0.target.path == "audio_tower"
        assert batch0.lane_ids == ("sample-0", "sample-2")
        group.resume(Continue())

        batch1 = group.next_target()
        assert batch1.target.path == "visual"
        assert batch1.lane_ids == ("sample-1", "sample-2")
        group.resume(Continue())

        batch2 = group.next_target()
        assert batch2.target.path == "model.layers.0"
        assert batch2.lane_ids == ("sample-0", "sample-1", "sample-2")
        group.resume(Continue())

        assert group.next_target() == RunCompleted(("sample-0", "sample-1", "sample-2"))
        group.close()

    def test_next_target_raises_when_path_outside_phase_order(self):
        group = RunGroup(
            "bad-phase",
            [
                Run(
                    "sample-0",
                    _generator([("process", "unknown", 0, "mm")]),
                    default_stage="process",
                )
            ],
            phase_order=("audio_tower", "visual"),
        )
        group.start()
        with pytest.raises(UnexpectedError, match="matches no phase"):
            group.next_target()
        assert all(run.is_closed for run in group.runs)
