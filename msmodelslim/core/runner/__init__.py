#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Public Run / RunGroup scheduling primitives (Feature 1).

Adapter Bridge (ForwardInvocation / TargetPlan / generated_forward_from) lives in
``generated_run`` and belongs to Feature 2 (Pausable Forward); it is intentionally
not re-exported here so Feature 1 does not depend on PausableForward.
"""

from msmodelslim.core.runner.run import Run
from msmodelslim.core.runner.run_group import RunGroup
from msmodelslim.core.runner.run_protocol import (
    Cancel,
    Continue,
    LaneInput,
    ReplaceOutput,
    RunCompleted,
    RunFailed,
    TargetBatch,
    TargetId,
    TargetInputs,
    TargetReached,
    run_forward_identity,
)

__all__ = [
    "Cancel",
    "Continue",
    "LaneInput",
    "ReplaceOutput",
    "Run",
    "RunCompleted",
    "RunFailed",
    "RunGroup",
    "TargetBatch",
    "TargetId",
    "TargetInputs",
    "TargetReached",
    "run_forward_identity",
]
