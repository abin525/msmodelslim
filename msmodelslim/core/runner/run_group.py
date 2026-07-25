#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Strict sample-lane barrier for one generated-forward processing stage."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence, Tuple

import torch

from msmodelslim.core.runner.run import Run
from msmodelslim.core.runner.run_protocol import (
    Cancel,
    Continue,
    Decision,
    LaneInput,
    ReplaceOutput,
    RunCompleted,
    RunFailed,
    TargetBatch,
    TargetInputs,
    TargetReached,
)
from msmodelslim.utils.exception import UnexpectedError


class RunGroup:
    """Own a fixed ordered set of sample lanes and advance them serially to barriers."""

    _TARGET_FIELDS = ("stage", "path", "occurrence", "branch")

    def __init__(
        self,
        group_id: str,
        runs: Sequence[Run],
        *,
        timeout_s: float = 30.0,
    ):
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("group_id must be a non-empty string")
        if not runs:
            raise ValueError("runs must not be empty")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        lane_ids = tuple(run.lane_id for run in runs)
        if len(set(lane_ids)) != len(lane_ids):
            raise ValueError("runs must have unique lane identities")
        self.group_id = group_id
        self.runs = tuple(runs)
        self.timeout_s = timeout_s
        self._started = False
        self._closed = False
        self._current_batch: TargetBatch | None = None

    @property
    def lane_ids(self) -> Tuple[str, ...]:
        """Return deterministic lane order."""
        return tuple(run.lane_id for run in self.runs)

    def start(self) -> None:
        """Start every lane, closing the group if any lane rejects startup."""
        if self._started:
            raise UnexpectedError(f"group_id={self.group_id} is already started")
        try:
            for run in self.runs:
                run.start()
        except Exception:
            self.close()
            raise
        self._started = True

    def next_target(self) -> TargetBatch | RunCompleted:
        """Advance lanes serially and return one strict target barrier."""
        if not self._started or self._closed:
            raise UnexpectedError(
                f"group_id={self.group_id} next_target requires an active group"
            )
        if self._current_batch is not None:
            raise UnexpectedError(
                f"group_id={self.group_id} must resume the current target first"
            )
        events = tuple(run.next_event() for run in self.runs)
        failures = tuple(event for event in events if isinstance(event, RunFailed))
        if failures:
            failure = failures[0]
            self._abort(f"lane failed: {failure.cause}")
            raise UnexpectedError(
                f"group_id={self.group_id} lane_id={failure.lanes[0]} "
                f"target={failure.target} lane failed: {failure.cause}"
            ) from failure.cause
        completed = tuple(event for event in events if isinstance(event, RunCompleted))
        reached = tuple(event for event in events if isinstance(event, TargetReached))
        if completed:
            if len(completed) == len(self.runs):
                return RunCompleted(self.lane_ids)
            ended = tuple(event.lanes[0] for event in completed)
            active = tuple(event.lane_id for event in reached)
            self._abort("lanes ended out of sync")
            raise UnexpectedError(
                f"group_id={self.group_id} ended before barrier: "
                f"ended={ended} active={active}"
            )
        if len(reached) != len(self.runs):
            self._abort("invalid lane events")
            raise UnexpectedError(
                f"group_id={self.group_id} expected target events={len(self.runs)} "
                f"actual={len(reached)}"
            )
        self._validate_targets(reached)
        batch = TargetBatch(
            target=reached[0].target,
            module=reached[0].module,
            events=reached,
        )
        self._current_batch = batch
        return batch

    def resume(self, decision: Decision) -> None:
        """Apply one group decision, or lane-specific replacement outputs."""
        if self._current_batch is None:
            raise UnexpectedError(f"group_id={self.group_id} has no target to resume")
        if isinstance(decision, Cancel):
            self.cancel(decision.reason)
            return
        if isinstance(decision, Continue):
            decisions = {lane_id: decision for lane_id in self.lane_ids}
        elif isinstance(decision, ReplaceOutput):
            if isinstance(decision.value, Mapping):
                expected = set(self.lane_ids)
                actual = set(decision.value)
                if actual != expected:
                    missing = sorted(expected - actual)
                    extra = sorted(actual - expected)
                    raise UnexpectedError(
                        f"group_id={self.group_id} replacement lanes "
                        f"missing={missing} extra={extra}"
                    )
                decisions = {
                    lane_id: ReplaceOutput(decision.value[lane_id])
                    for lane_id in self.lane_ids
                }
            else:
                decisions = {
                    lane_id: ReplaceOutput(decision.value)
                    for lane_id in self.lane_ids
                }
        else:
            raise TypeError(f"unsupported group decision: {type(decision).__name__}")
        try:
            for run in self.runs:
                run.resume(decisions[run.lane_id])
        except Exception as error:
            self._abort(f"resume failed: {error}")
            raise
        self._current_batch = None

    def inject_inputs(
        self,
        target_batch: TargetBatch,
        saved_inputs: TargetInputs,
    ) -> TargetBatch:
        """Inject restored pre-hook inputs into the currently paused barrier."""
        if target_batch is not self._current_batch:
            raise UnexpectedError(
                f"group_id={self.group_id} input injection requires the current barrier"
            )
        if saved_inputs.target != target_batch.target:
            raise UnexpectedError(
                f"group_id={self.group_id} input target expected={target_batch.target} "
                f"actual={saved_inputs.target}"
            )
        expected_lanes = set(self.lane_ids)
        actual_lanes = set(saved_inputs.lanes)
        if actual_lanes != expected_lanes:
            raise UnexpectedError(
                f"group_id={self.group_id} input lanes expected={sorted(expected_lanes)} "
                f"actual={sorted(actual_lanes)}"
            )
        live_inputs = target_batch.inputs
        injected_events = []
        try:
            for run in self.runs:
                lane_id = run.lane_id
                aligned = _align_lane_input(
                    saved_inputs.lanes[lane_id],
                    live_inputs[lane_id],
                    lane_id=lane_id,
                )
                injected_events.append(run._inject_inputs(aligned))
        except Exception as error:
            self._abort(f"input injection failed: {error}")
            raise
        injected = replace(target_batch, events=tuple(injected_events))
        self._current_batch = injected
        return injected

    def cancel(self, reason: str) -> None:
        """Cancel and close every lane."""
        self._abort(reason)

    def close(self) -> None:
        """Idempotently close every lane."""
        if self._closed:
            return
        failures = []
        for run in self.runs:
            try:
                run.close()
            except Exception as error:  # noqa: BLE001 - aggregate cleanup diagnostics
                failures.append(f"lane_id={run.lane_id}: {error}")
        self._current_batch = None
        self._closed = True
        if failures:
            raise UnexpectedError(
                f"group_id={self.group_id} close failures={failures}"
            )

    def _abort(self, reason: str) -> None:
        failures = []
        for run in self.runs:
            try:
                run.cancel(reason)
            except Exception as error:  # noqa: BLE001 - preserve all cleanup failures
                failures.append(f"lane_id={run.lane_id}: {error}")
        self._current_batch = None
        self._closed = True
        if failures:
            raise UnexpectedError(
                f"group_id={self.group_id} cancel failures={failures}"
            )

    def _validate_targets(self, events: Tuple[TargetReached, ...]) -> None:
        expected = events[0].target
        for event in events[1:]:
            for field_name in self._TARGET_FIELDS:
                expected_value = getattr(expected, field_name)
                actual_value = getattr(event.target, field_name)
                if actual_value != expected_value:
                    self._abort("target drift")
                    raise UnexpectedError(
                        f"group_id={self.group_id} lane_id={event.lane_id} "
                        f"field={field_name} expected={expected_value} actual={actual_value}"
                    )


def _align_lane_input(
    saved: LaneInput,
    live: LaneInput,
    *,
    lane_id: str,
) -> LaneInput:
    args = _align_value(saved.args, live.args, path=f"{lane_id}.args")
    kwargs = _align_value(dict(saved.kwargs), dict(live.kwargs), path=f"{lane_id}.kwargs")
    return LaneInput(tuple(args), kwargs)


def _align_value(saved: Any, live: Any, *, path: str) -> Any:
    if isinstance(live, torch.Tensor):
        if not isinstance(saved, torch.Tensor):
            raise UnexpectedError(f"input path={path} expected=tensor actual={type(saved).__name__}")
        if saved.shape != live.shape:
            raise UnexpectedError(
                f"input path={path} shape expected={tuple(live.shape)} actual={tuple(saved.shape)}"
            )
        if saved.dtype != live.dtype:
            raise UnexpectedError(
                f"input path={path} dtype expected={live.dtype} actual={saved.dtype}"
            )
        return saved.to(device=live.device)
    if isinstance(live, tuple):
        if not isinstance(saved, tuple) or len(saved) != len(live):
            raise UnexpectedError(f"input path={path} tuple structure mismatch")
        return tuple(
            _align_value(saved_item, live_item, path=f"{path}[{index}]")
            for index, (saved_item, live_item) in enumerate(zip(saved, live))
        )
    if isinstance(live, list):
        if not isinstance(saved, list) or len(saved) != len(live):
            raise UnexpectedError(f"input path={path} list structure mismatch")
        return [
            _align_value(saved_item, live_item, path=f"{path}[{index}]")
            for index, (saved_item, live_item) in enumerate(zip(saved, live))
        ]
    if isinstance(live, Mapping):
        if not isinstance(saved, Mapping) or set(saved) != set(live):
            raise UnexpectedError(f"input path={path} mapping keys mismatch")
        return {
            key: _align_value(saved[key], live[key], path=f"{path}.{key}")
            for key in live
        }
    if type(saved) is not type(live):
        raise UnexpectedError(
            f"input path={path} type expected={type(live).__name__} actual={type(saved).__name__}"
        )
    return saved
