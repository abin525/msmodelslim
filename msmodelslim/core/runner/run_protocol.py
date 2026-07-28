#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Minimal events and decisions for one generated-forward sample barrier."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple, Union

from torch import nn


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class TargetId:
    """Stable identity shared by all sample lanes at one processing barrier."""

    stage: str
    path: str
    occurrence: int
    branch: str = ""

    def __post_init__(self) -> None:
        _require_text("stage", self.stage)
        _require_text("path", self.path)
        if not isinstance(self.occurrence, int) or isinstance(self.occurrence, bool) or self.occurrence < 0:
            raise ValueError("occurrence must be a non-negative integer")
        if not isinstance(self.branch, str):
            raise ValueError("branch must be a string")

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-compatible identity data."""
        return {
            "stage": self.stage,
            "path": self.path,
            "occurrence": self.occurrence,
            "branch": self.branch,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TargetId":
        """Build an identity from validated checkpoint metadata."""
        return cls(
            stage=str(value["stage"]),
            path=str(value["path"]),
            occurrence=int(value["occurrence"]),
            branch=str(value.get("branch", "")),
        )


@dataclass(frozen=True)
class LaneInput:
    """One lane's complete positional and keyword inputs at a target."""

    args: Tuple[Any, ...]
    kwargs: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(self, "kwargs", MappingProxyType(dict(self.kwargs)))


@dataclass(frozen=True)
class TargetInputs:
    """Persistable inputs for all lanes at one exact target identity."""

    target: TargetId
    lanes: Mapping[str, LaneInput]

    def __post_init__(self) -> None:
        lanes = dict(self.lanes)
        if not lanes or any(not lane_id for lane_id in lanes):
            raise ValueError("lanes must contain non-empty identities")
        if len(lanes) != len(set(lanes)):
            raise ValueError("lane identities must be unique")
        object.__setattr__(self, "lanes", MappingProxyType(lanes))


@dataclass(frozen=True)
class TargetReached:
    """One native-forward lane paused before executing one target module."""

    lane_id: str
    target: TargetId
    module: nn.Module
    args: Tuple[Any, ...]
    kwargs: Mapping[str, Any]

    def __post_init__(self) -> None:
        _require_text("lane_id", self.lane_id)
        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(self, "kwargs", MappingProxyType(dict(self.kwargs)))

    @property
    def lane_input(self) -> LaneInput:
        """Return the captured target input for persistence or processing."""
        return LaneInput(self.args, self.kwargs)


@dataclass(frozen=True)
class RunCompleted:
    """The listed lane or lanes completed native forward together."""

    lanes: Tuple[str, ...]

    def __post_init__(self) -> None:
        lanes = tuple(self.lanes)
        if not lanes or any(not lane for lane in lanes):
            raise ValueError("lanes must contain non-empty identities")
        object.__setattr__(self, "lanes", lanes)


@dataclass(frozen=True)
class RunFailed:
    """A lane failed while advancing, resuming, cancelling, or closing."""

    lanes: Tuple[str, ...]
    cause: BaseException
    target: Optional[TargetId] = None

    def __post_init__(self) -> None:
        lanes = tuple(self.lanes)
        if not lanes or any(not lane for lane in lanes):
            raise ValueError("lanes must contain non-empty identities")
        object.__setattr__(self, "lanes", lanes)


RunEvent = Union[TargetReached, RunCompleted, RunFailed]


@dataclass(frozen=True)
class Continue:
    """Execute the current module normally, including any in-place model changes."""


@dataclass(frozen=True)
class ReplaceOutput:
    """Replace the current module output; this never changes module inputs."""

    value: Any


@dataclass(frozen=True)
class Cancel:
    """Cancel the current lane or sample barrier with a diagnostic reason."""

    reason: str

    def __post_init__(self) -> None:
        _require_text("reason", self.reason)


Decision = Union[Continue, ReplaceOutput, Cancel]


@dataclass(frozen=True)
class TargetBatch:
    """Barrier-consistent target events for a fixed ordered set of sample lanes."""

    target: TargetId
    module: nn.Module
    events: Tuple[TargetReached, ...]

    def __post_init__(self) -> None:
        events = tuple(self.events)
        if not events:
            raise ValueError("events must not be empty")
        if any(event.target != self.target for event in events):
            raise ValueError("all events must have the batch target")
        lane_ids = tuple(event.lane_id for event in events)
        if len(set(lane_ids)) != len(lane_ids):
            raise ValueError("events must have unique lane identities")
        object.__setattr__(self, "events", events)

    @property
    def lane_ids(self) -> Tuple[str, ...]:
        """Return lane identities in deterministic group order."""
        return tuple(event.lane_id for event in self.events)

    @property
    def inputs(self) -> Mapping[str, LaneInput]:
        """Return an immutable lane-to-input mapping."""
        return MappingProxyType({
            event.lane_id: event.lane_input
            for event in self.events
        })


# ---------------------------------------------------------------------------
# Runner-owned sample identity (Feature 1; not part of PausableForward).
# ---------------------------------------------------------------------------
_RUN_IDENTITY: ContextVar[Optional[Tuple[str, str]]] = ContextVar(
    "msmodelslim_run_identity", default=None
)


@contextmanager
def run_forward_identity(run_id: str, sample_id: str) -> Iterator[None]:
    """Bind runner-owned identity while constructing/advancing a sample generator."""
    token = _RUN_IDENTITY.set((run_id, sample_id))
    try:
        yield
    finally:
        _RUN_IDENTITY.reset(token)


def get_run_forward_identity() -> Tuple[str, str]:
    value = _RUN_IDENTITY.get()
    if value is None:
        return ("", "")
    return value

