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

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
from typing_extensions import Protocol, runtime_checkable


@dataclass(frozen=True)
class MetricSpec:
    """Resolved metric configuration consumed by the comparison engine."""

    name: str
    threshold: Optional[float] = None
    gating: bool = True
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MetricContext:
    """Stable runtime context supplied to every metric."""

    processor: str
    decoder: str
    structure: str
    structure_type: str
    side: str
    invocation: int
    path: str


@dataclass(frozen=True)
class MetricViolation:
    """One concrete threshold condition that a metric did not satisfy."""

    name: str
    value: Any
    threshold: Any
    comparison: Optional[str] = None


@dataclass(frozen=True)
class MetricResult:
    """One metric decision and its serializable observations."""

    name: str
    passed: bool
    value: Any
    threshold: Any
    observations: Dict[str, Any] = field(default_factory=dict)
    violations: Tuple[MetricViolation, ...] = field(default_factory=tuple)


@runtime_checkable
class LosslessMetric(Protocol):
    """Third-party metric contract."""

    name: str

    def validate(self, spec: MetricSpec) -> None:
        """Validate one resolved configuration before model execution."""

    def evaluate(
        self,
        reference: torch.Tensor,
        processed: torch.Tensor,
        context: MetricContext,
        spec: MetricSpec,
    ) -> MetricResult:
        """Compare one tensor pair without mutating either tensor."""
