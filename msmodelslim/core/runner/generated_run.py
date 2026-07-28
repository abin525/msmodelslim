#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Compatibility bridge from native forward invocation to generated schedules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence, Tuple, Union

from torch import nn

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.runner.pausable_forward import (
    CONTINUE_FORWARD,
    PauseCapture,
    PausableForward,
    PauseSpec,
)
from msmodelslim.core.runner.run_protocol import (
    Cancel,
    Continue,
    Decision,
    ReplaceOutput,
)


@dataclass(frozen=True)
class ForwardInvocation:
    """One model-native forward call, independent of pause-target policy."""

    module: nn.Module
    forward_args: Tuple[Any, ...] = ()
    forward_kwargs: Mapping[str, Any] = field(default_factory=dict)
    on_pause: Optional[Callable[[PauseCapture], None]] = None
    run_id: str = ""
    sample_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.module, nn.Module):
            raise ValueError("module must be an nn.Module")
        object.__setattr__(self, "forward_args", tuple(self.forward_args))
        object.__setattr__(self, "forward_kwargs", dict(self.forward_kwargs))

    @classmethod
    def from_inputs(
        cls,
        module: nn.Module,
        inputs: Any,
        *,
        on_pause: Optional[Callable[[PauseCapture], None]] = None,
        run_id: str = "",
        sample_id: str = "",
    ) -> "ForwardInvocation":
        """Normalize dict, list/tuple, or single model input into one invocation."""
        if not isinstance(module, nn.Module):
            raise ValueError("module must be an nn.Module")
        if isinstance(inputs, Mapping):
            args = ()
            kwargs = dict(inputs)
        elif isinstance(inputs, (list, tuple)):
            args = tuple(inputs)
            kwargs = {}
        else:
            args = (inputs,)
            kwargs = {}
        return cls(
            module=module,
            forward_args=args,
            forward_kwargs=kwargs,
            on_pause=on_pause,
            run_id=run_id,
            sample_id=sample_id,
        )


@dataclass(frozen=True)
class TargetPlan:
    """Adapter-declared target identity and private native-forward pause policy."""

    stage: str
    pause_at: Union[PauseSpec, Sequence[PauseSpec]]
    name_prefix: str = ""
    branch: str = ""
    wait_timeout_s: float = 30.0
    join_timeout_s: float = 30.0

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or not self.stage:
            raise ValueError("stage must be a non-empty string")
        if not isinstance(self.branch, str):
            raise ValueError("branch must be a string")
        if self.wait_timeout_s <= 0 or self.join_timeout_s <= 0:
            raise ValueError("forward timeouts must be positive")


class GeneratedForwardBridge(Iterator[ProcessRequest]):
    """Full generator facade over :class:`PausableForward`.

    ``send(None)`` preserves the legacy generated-forward convention and means
    continue. New Run code uses :meth:`send_decision`, allowing
    ``ReplaceOutput(None)`` to remain distinct.
    """

    def __init__(self, invocation: ForwardInvocation, plan: TargetPlan):
        self.invocation = invocation
        self.plan = plan
        self._pausable = PausableForward(
            invocation.module,
            pause_at=plan.pause_at,
            name_prefix=plan.name_prefix,
            on_pause=invocation.on_pause,
            run_id=invocation.run_id,
            sample_id=invocation.sample_id,
            wait_timeout_s=plan.wait_timeout_s,
            join_timeout_s=plan.join_timeout_s,
        )
        self._generator = self._pausable(
            dict(invocation.forward_kwargs),
            forward_args=invocation.forward_args,
        )
        self._closed = False

    @property
    def has_live_worker(self) -> bool:
        """Return whether this bridge still owns a live native-forward worker."""
        return self._pausable.has_live_worker

    def __iter__(self) -> "GeneratedForwardBridge":
        return self

    def __next__(self) -> ProcessRequest:
        return self._map_request(next(self._generator))

    def send(self, value: Any) -> ProcessRequest:
        """Preserve the existing generator protocol where ``None`` means continue."""
        feedback = CONTINUE_FORWARD if value is None else value
        return self._map_request(self._generator.send(feedback))

    def send_decision(self, decision: Decision) -> ProcessRequest:
        """Apply an explicit Run decision without overloading ``None``."""
        if isinstance(decision, Continue):
            feedback = CONTINUE_FORWARD
        elif isinstance(decision, ReplaceOutput):
            feedback = decision.value
        elif isinstance(decision, Cancel):
            self.close()
            raise StopIteration
        else:
            raise TypeError(f"unsupported forward decision: {type(decision).__name__}")
        self._pausable._set_explicit_feedback(replace=isinstance(decision, ReplaceOutput))
        return self._map_request(self._generator.send(feedback))

    def throw(self, typ, val=None, tb=None):
        """Delegate full generator exception injection semantics."""
        try:
            if val is None and tb is None:
                return self._map_request(self._generator.throw(typ))
            if tb is None:
                return self._map_request(self._generator.throw(typ, val))
            return self._map_request(self._generator.throw(typ, val, tb))
        finally:
            if self._generator.gi_frame is None:
                self._closed = True

    def close(self) -> None:
        """Idempotently close the bridge and boundedly release native resources."""
        if self._closed:
            return
        self._closed = True
        self._generator.close()

    def inject_inputs(self, args: Tuple[Any, ...], kwargs: Mapping[str, Any]) -> None:
        """Internal bridge hook used only by RunGroup input restoration."""
        self._pausable.inject_inputs(tuple(args), dict(kwargs))

    def _map_request(self, request: ProcessRequest) -> ProcessRequest:
        request.stage = self.plan.stage
        request.branch = self.plan.branch
        return request


def generated_forward_from(
    invocation: ForwardInvocation,
    plan: TargetPlan,
) -> GeneratedForwardBridge:
    """Convert a native invocation and target plan into the legacy generator API."""
    return GeneratedForwardBridge(invocation, plan)


def pausable_generated_forward_func(
    module: nn.Module,
    inputs: Any,
    *,
    pause_at: Union[PauseSpec, Sequence[PauseSpec]],
    stage: str = "process",
    branch: str = "",
    name_prefix: str = "",
    on_pause: Optional[Callable[[PauseCapture], None]] = None,
    run_id: str = "",
    sample_id: str = "",
    wait_timeout_s: float = 30.0,
    join_timeout_s: float = 30.0,
) -> GeneratedForwardBridge:
    """Compatibility wrapper implemented as ``ForwardInvocation + TargetPlan``."""
    invocation = ForwardInvocation.from_inputs(
        module,
        inputs,
        on_pause=on_pause,
        run_id=run_id,
        sample_id=sample_id,
    )
    plan = TargetPlan(
        stage=stage,
        pause_at=pause_at,
        branch=branch,
        name_prefix=name_prefix,
        wait_timeout_s=wait_timeout_s,
        join_timeout_s=join_timeout_s,
    )
    return generated_forward_from(invocation, plan)
