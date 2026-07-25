#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Sample-lane Run and multi-lane RunGroup barrier (strict or heterogeneous)."""

from __future__ import annotations

from dataclasses import replace
from enum import Enum
from fnmatch import fnmatch
from typing import Any, Dict, Generator, Mapping, Optional, Sequence, Set, Tuple

import torch

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.runner.pausable_forward import (
    CONTINUE_FORWARD,
    pausable_forward_identity,
)
from msmodelslim.core.runner.run_protocol import (
    Cancel,
    Continue,
    Decision,
    LaneInput,
    ReplaceOutput,
    RunCompleted,
    RunEvent,
    RunFailed,
    TargetBatch,
    TargetId,
    TargetInputs,
    TargetReached,
)
from msmodelslim.utils.exception import UnexpectedError
from msmodelslim.utils.logging import get_logger


class _LaneState(str, Enum):
    NEW = "NEW"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    CLOSED = "CLOSED"


class Run:
    """Own one calibration sample's compatible generated-forward lane."""

    def __init__(
        self,
        lane_id: str,
        generator: Generator[ProcessRequest, Any, None],
        *,
        default_stage: str,
        default_branch: str = "",
        run_id: str = "",
    ):
        if not isinstance(lane_id, str) or not lane_id:
            raise ValueError("lane_id must be a non-empty string")
        if not isinstance(default_stage, str) or not default_stage:
            raise ValueError("default_stage must be a non-empty string")
        if not hasattr(generator, "send") or not hasattr(generator, "close"):
            raise ValueError("generator must implement send() and close()")
        self.lane_id = lane_id
        self.run_id = run_id or lane_id
        self.generator = generator
        self.default_stage = default_stage
        self.default_branch = default_branch
        self._state = _LaneState.NEW
        self._pending_decision: Optional[Decision] = None
        self._current: Optional[TargetReached] = None
        self._occurrences = {}

    @property
    def is_terminal(self) -> bool:
        """Return whether this lane no longer accepts execution decisions."""
        return self._state in {
            _LaneState.COMPLETED,
            _LaneState.FAILED,
            _LaneState.CANCELLED,
            _LaneState.CLOSED,
        }

    @property
    def is_closed(self) -> bool:
        """Return whether generator resources have been released."""
        return self._state == _LaneState.CLOSED

    @property
    def current_target(self) -> Optional[TargetId]:
        """Return the currently paused target, if any."""
        return None if self._current is None else self._current.target

    def start(self) -> None:
        """Make a new lane ready for its first :meth:`next_event` call."""
        if self._state != _LaneState.NEW:
            raise UnexpectedError(f"lane_id={self.lane_id} start expected=NEW actual={self._state.value}")
        self._state = _LaneState.RUNNING

    def next_event(self) -> RunEvent:
        """Advance serially until this lane reaches a target, completes, or fails."""
        if self._state == _LaneState.NEW:
            return self._fail(UnexpectedError(f"lane_id={self.lane_id} must start before next_event"))
        if self._state == _LaneState.WAITING:
            return self._fail(UnexpectedError(f"lane_id={self.lane_id} requires resume before next_event"))
        if self.is_terminal:
            if self._state == _LaneState.COMPLETED:
                return RunCompleted((self.lane_id,))
            return self._fail(UnexpectedError(f"lane_id={self.lane_id} is terminal state={self._state.value}"))
        try:
            with pausable_forward_identity(self.run_id, self.lane_id):
                if self._pending_decision is None:
                    request = next(self.generator)
                else:
                    decision = self._pending_decision
                    self._pending_decision = None
                    send_decision = getattr(self.generator, "send_decision", None)
                    if callable(send_decision):
                        request = send_decision(decision)
                    elif isinstance(decision, Continue):
                        request = self.generator.send(CONTINUE_FORWARD)
                    elif isinstance(decision, ReplaceOutput):
                        request = self.generator.send(decision.value)
                    else:
                        raise UnexpectedError(f"lane_id={self.lane_id} unsupported decision={type(decision).__name__}")
        except StopIteration:
            self._current = None
            self._state = _LaneState.COMPLETED
            return RunCompleted((self.lane_id,))
        except BaseException as error:  # noqa: BLE001 - surfaced as a typed lane event
            return self._fail(error)
        if not isinstance(request, ProcessRequest):
            return self._fail(
                UnexpectedError(f"lane_id={self.lane_id} expected ProcessRequest actual={type(request).__name__}")
            )
        event = self._target_event(request)
        self._current = event
        self._state = _LaneState.WAITING
        return event

    def resume(self, decision: Decision) -> None:
        """Record an explicit output decision for the currently paused target."""
        if self._state != _LaneState.WAITING:
            raise UnexpectedError(f"lane_id={self.lane_id} resume expected=WAITING actual={self._state.value}")
        if isinstance(decision, Cancel):
            self.cancel(decision.reason)
            return
        if not isinstance(decision, (Continue, ReplaceOutput)):
            raise TypeError(f"unsupported decision: {type(decision).__name__}")
        self._pending_decision = decision
        self._current = None
        self._state = _LaneState.RUNNING

    def cancel(self, reason: str) -> None:
        """Cancel and close this lane idempotently."""
        _ = reason
        if self._state == _LaneState.CLOSED:
            return
        self._state = _LaneState.CANCELLED
        self.close()

    def close(self) -> None:
        """Idempotently close the compatible generator and its worker."""
        if self._state == _LaneState.CLOSED:
            return
        try:
            self.generator.close()
        finally:
            self._current = None
            self._pending_decision = None
            self._state = _LaneState.CLOSED

    def _inject_inputs(self, lane_input: LaneInput) -> TargetReached:
        """Internal pre-hook input injection used only through RunGroup."""
        if self._state != _LaneState.WAITING or self._current is None:
            raise UnexpectedError(f"lane_id={self.lane_id} input injection requires a paused target")
        inject = getattr(self.generator, "inject_inputs", None)
        if not callable(inject):
            raise UnexpectedError(f"lane_id={self.lane_id} generated forward does not support input injection")
        inject(lane_input.args, lane_input.kwargs)
        self._current = replace(
            self._current,
            args=lane_input.args,
            kwargs=lane_input.kwargs,
        )
        return self._current

    def _target_event(self, request: ProcessRequest) -> TargetReached:
        path = request.name or "<root>"
        discovered = self._occurrences.get(path, 0)
        occurrence = request.occurrence if request.occurrence else discovered
        self._occurrences[path] = max(discovered, occurrence) + 1
        target = TargetId(
            stage=request.stage or self.default_stage,
            path=path,
            occurrence=occurrence,
            branch=request.branch or self.default_branch,
        )
        request.run_id = request.run_id or self.run_id
        request.sample_id = request.sample_id or self.lane_id
        request.target_id = request.target_id or f"{path}#{occurrence}"
        request.occurrence = occurrence
        request.stage = target.stage
        request.branch = target.branch
        return TargetReached(
            lane_id=self.lane_id,
            target=target,
            module=request.module,
            args=tuple(request.args),
            kwargs=dict(request.kwargs),
        )

    def _fail(self, cause: BaseException) -> RunFailed:
        target = self.current_target
        self._state = _LaneState.FAILED
        return RunFailed((self.lane_id,), cause, target)


class RunGroup:
    """Own a fixed ordered set of sample lanes and advance them to barriers.

    Strict mode (default): every active lane must share one TargetId.
    Heterogeneous mode (``phase_order`` set): cohort lanes that share the earliest
    ready target by coarse phase order; other ready lanes stay parked.
    """

    _TARGET_FIELDS = ("stage", "path", "occurrence", "branch")

    def __init__(
        self,
        group_id: str,
        runs: Sequence[Run],
        *,
        timeout_s: float = 30.0,
        phase_order: Sequence[str] | None = None,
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
        phases = tuple(phase_order) if phase_order else ()
        if any(not isinstance(phase, str) or not phase for phase in phases):
            raise ValueError("phase_order entries must be non-empty strings")
        self.group_id = group_id
        self.runs = tuple(runs)
        self.timeout_s = timeout_s
        self.phase_order = phases
        self._heterogeneous = bool(phases)
        self._started = False
        self._closed = False
        self._current_batch: TargetBatch | None = None
        self._parked: Dict[str, TargetReached] = {}
        self._done: Set[str] = set()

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
        """Advance lanes and return the next strict or heterogeneous target cohort."""
        if not self._started or self._closed:
            raise UnexpectedError(f"group_id={self.group_id} next_target requires an active group")
        if self._current_batch is not None:
            raise UnexpectedError(f"group_id={self.group_id} must resume the current target first")
        if self._heterogeneous:
            return self._next_target_heterogeneous()
        return self._next_target_strict()

    def resume(self, decision: Decision) -> None:
        """Apply one group decision, or lane-specific replacement outputs."""
        if self._current_batch is None:
            raise UnexpectedError(f"group_id={self.group_id} has no target to resume")
        batch_lane_ids = self._current_batch.lane_ids
        if isinstance(decision, Cancel):
            self.cancel(decision.reason)
            return
        if isinstance(decision, Continue):
            decisions = {lane_id: decision for lane_id in batch_lane_ids}
        elif isinstance(decision, ReplaceOutput):
            if isinstance(decision.value, Mapping):
                expected = set(batch_lane_ids)
                actual = set(decision.value)
                if actual != expected:
                    missing = sorted(expected - actual)
                    extra = sorted(actual - expected)
                    raise UnexpectedError(
                        f"group_id={self.group_id} replacement lanes missing={missing} extra={extra}; "
                        "hint: mapping must cover exactly the current cohort lane_ids"
                    )
                decisions = {lane_id: ReplaceOutput(decision.value[lane_id]) for lane_id in batch_lane_ids}
            else:
                decisions = {lane_id: ReplaceOutput(decision.value) for lane_id in batch_lane_ids}
        else:
            raise TypeError(f"unsupported group decision: {type(decision).__name__}")
        try:
            for run in self.runs:
                if run.lane_id in decisions:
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
            raise UnexpectedError(f"group_id={self.group_id} input injection requires the current barrier")
        if saved_inputs.target != target_batch.target:
            raise UnexpectedError(
                f"group_id={self.group_id} input target expected={target_batch.target} actual={saved_inputs.target}"
            )
        expected_lanes = set(target_batch.lane_ids)
        actual_lanes = set(saved_inputs.lanes)
        if actual_lanes != expected_lanes:
            raise UnexpectedError(
                f"group_id={self.group_id} input lanes expected={sorted(expected_lanes)} actual={sorted(actual_lanes)}"
            )
        live_inputs = target_batch.inputs
        injected_events = []
        try:
            run_by_id = {run.lane_id: run for run in self.runs}
            for lane_id in target_batch.lane_ids:
                aligned = _align_lane_input(
                    saved_inputs.lanes[lane_id],
                    live_inputs[lane_id],
                    lane_id=lane_id,
                )
                injected_events.append(run_by_id[lane_id]._inject_inputs(aligned))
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
        self._parked.clear()
        self._closed = True
        if failures:
            raise UnexpectedError(f"group_id={self.group_id} close failures={failures}")

    def _next_target_strict(self) -> TargetBatch | RunCompleted:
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
                f"group_id={self.group_id} ended before barrier: ended={ended} active={active}; "
                "hint: samples may have divergent pipelines — enable heterogeneous scheduling "
                "via HeterogeneousScheduleOptionalInterface if intentional"
            )
        if len(reached) != len(self.runs):
            self._abort("invalid lane events")
            raise UnexpectedError(
                f"group_id={self.group_id} expected target events={len(self.runs)} actual={len(reached)}"
            )
        self._validate_targets(reached)
        batch = TargetBatch(
            target=reached[0].target,
            module=reached[0].module,
            events=reached,
        )
        self._current_batch = batch
        return batch

    def _next_target_heterogeneous(self) -> TargetBatch | RunCompleted:
        ready: list[TargetReached] = []
        for run in self.runs:
            lane_id = run.lane_id
            if lane_id in self._done:
                continue
            parked = self._parked.pop(lane_id, None)
            if parked is not None:
                ready.append(parked)
                continue
            event = run.next_event()
            if isinstance(event, RunFailed):
                self._abort(f"lane failed: {event.cause}")
                raise UnexpectedError(
                    f"group_id={self.group_id} lane_id={event.lanes[0]} "
                    f"target={event.target} lane failed: {event.cause}"
                ) from event.cause
            if isinstance(event, RunCompleted):
                self._done.add(lane_id)
                continue
            if isinstance(event, TargetReached):
                ready.append(event)
                continue
            self._abort("invalid lane events")
            raise UnexpectedError(f"group_id={self.group_id} lane_id={lane_id} unexpected event={type(event).__name__}")
        if not ready:
            if len(self._done) == len(self.runs):
                return RunCompleted(self.lane_ids)
            self._abort("no ready targets")
            raise UnexpectedError(
                f"group_id={self.group_id} heterogeneous schedule has no ready targets; done={sorted(self._done)}"
            )
        selected = self._select_cohort_target(ready)
        cohort = tuple(event for event in ready if event.target == selected)
        for event in ready:
            if event.target != selected:
                self._parked[event.lane_id] = event
        get_logger().info(
            "Heterogeneous cohort path=%s lanes=%s parked=%s",
            selected.path,
            tuple(event.lane_id for event in cohort),
            tuple(sorted(self._parked)),
        )
        self._validate_targets(cohort)
        batch = TargetBatch(
            target=selected,
            module=cohort[0].module,
            events=cohort,
        )
        self._current_batch = batch
        return batch

    def _select_cohort_target(self, ready: Sequence[TargetReached]) -> TargetId:
        def sort_key(event: TargetReached) -> Tuple[Any, ...]:
            return (
                self._phase_index(event.target.path),
                event.target.occurrence,
                event.target.path,
                event.target.stage,
                event.target.branch,
            )

        return min(ready, key=sort_key).target

    def _phase_index(self, path: str) -> int:
        for index, pattern in enumerate(self.phase_order):
            if fnmatch(path, pattern):
                return index
        self._abort("path outside phase_order")
        raise UnexpectedError(
            f"group_id={self.group_id} path={path} matches no phase in phase_order={list(self.phase_order)}; "
            "hint: extend get_target_phase_order() or ensure adapter paths stay within declared phases"
        )

    def _abort(self, reason: str) -> None:
        failures = []
        for run in self.runs:
            try:
                run.cancel(reason)
            except Exception as error:  # noqa: BLE001 - preserve all cleanup failures
                failures.append(f"lane_id={run.lane_id}: {error}")
        self._current_batch = None
        self._parked.clear()
        self._closed = True
        if failures:
            raise UnexpectedError(f"group_id={self.group_id} cancel failures={failures}")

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
                        f"field={field_name} expected={expected_value} actual={actual_value}; "
                        "hint: lanes may have diverged control flow (different TargetPlan/branch "
                        "or occurrence counting)"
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
            raise UnexpectedError(f"input path={path} shape expected={tuple(live.shape)} actual={tuple(saved.shape)}")
        if saved.dtype != live.dtype:
            raise UnexpectedError(f"input path={path} dtype expected={live.dtype} actual={saved.dtype}")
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
        return {key: _align_value(saved[key], live[key], path=f"{path}.{key}") for key in live}
    if type(saved) is not type(live):
        raise UnexpectedError(f"input path={path} type expected={type(live).__name__} actual={type(saved).__name__}")
    return saved
