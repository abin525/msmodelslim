#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""One generated-forward sample lane with explicit events and decisions."""

from __future__ import annotations

from dataclasses import replace
from enum import Enum
from typing import Any, Generator, Optional

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.runner.run_protocol import (
    Cancel,
    Continue,
    Decision,
    LaneInput,
    ReplaceOutput,
    RunCompleted,
    RunEvent,
    RunFailed,
    TargetId,
    TargetReached,
    run_forward_identity,
)
from msmodelslim.utils.exception import UnexpectedError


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
            raise UnexpectedError(
                f"lane_id={self.lane_id} start expected=NEW actual={self._state.value}"
            )
        self._state = _LaneState.RUNNING

    def next_event(self) -> RunEvent:
        """Advance serially until this lane reaches a target, completes, or fails."""
        if self._state == _LaneState.NEW:
            return self._fail(UnexpectedError(f"lane_id={self.lane_id} must start before next_event"))
        if self._state == _LaneState.WAITING:
            return self._fail(
                UnexpectedError(f"lane_id={self.lane_id} requires resume before next_event")
            )
        if self.is_terminal:
            if self._state == _LaneState.COMPLETED:
                return RunCompleted((self.lane_id,))
            return self._fail(
                UnexpectedError(f"lane_id={self.lane_id} is terminal state={self._state.value}")
            )
        try:
            with run_forward_identity(self.run_id, self.lane_id):
                if self._pending_decision is None:
                    request = next(self.generator)
                else:
                    decision = self._pending_decision
                    self._pending_decision = None
                    send_decision = getattr(self.generator, "send_decision", None)
                    if callable(send_decision):
                        request = send_decision(decision)
                    elif isinstance(decision, Continue):
                        # Legacy generators: send(None) means continue.
                        # Bridge generators expose send_decision and take the branch above.
                        request = self.generator.send(None)
                    elif isinstance(decision, ReplaceOutput):
                        request = self.generator.send(decision.value)
                    else:
                        raise UnexpectedError(
                            f"lane_id={self.lane_id} unsupported decision={type(decision).__name__}"
                        )
        except StopIteration:
            self._current = None
            self._state = _LaneState.COMPLETED
            return RunCompleted((self.lane_id,))
        except BaseException as error:  # noqa: BLE001 - surfaced as a typed lane event
            return self._fail(error)
        if not isinstance(request, ProcessRequest):
            return self._fail(
                UnexpectedError(
                    f"lane_id={self.lane_id} expected ProcessRequest actual={type(request).__name__}"
                )
            )
        event = self._target_event(request)
        self._current = event
        self._state = _LaneState.WAITING
        return event

    def resume(self, decision: Decision) -> None:
        """Record an explicit output decision for the currently paused target."""
        if self._state != _LaneState.WAITING:
            raise UnexpectedError(
                f"lane_id={self.lane_id} resume expected=WAITING actual={self._state.value}"
            )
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
            raise UnexpectedError(
                f"lane_id={self.lane_id} input injection requires a paused target"
            )
        inject = getattr(self.generator, "inject_inputs", None)
        if not callable(inject):
            raise UnexpectedError(
                f"lane_id={self.lane_id} generated forward does not support input injection"
            )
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
