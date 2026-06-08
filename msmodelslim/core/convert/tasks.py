#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
IR-level work units for parallel conversion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from torch import nn

from msmodelslim.core.convert.edges import RouteConstraints
from msmodelslim.core.convert.edges import TransformEdge
from msmodelslim.core.convert.types import IRKind, SourceIR, TensorRef


@dataclass
class IRTask:
    """
    One convertible unit (typically one linear module on the virtual tree).

    Scheduling granularity is ``dependency_group`` by default so partner tensors
    across shards load together (cf. model_free_ptq inverse_weight_map).
    """

    module_path: str
    source_ir: SourceIR
    target_ir: IRKind
    tensor_bindings: dict[str, TensorRef]
    inverse_weight_map: dict[str, list[str] | None]
    route_constraints: RouteConstraints | None = None
    estimated_bytes: int = 0
    device: str = "cpu"
    meta: dict[str, Any] = field(default_factory=dict)

    def create_empty_module(self) -> nn.Module:
        """Build placeholder module for this task; filled by lazy_init in worker."""
        from msmodelslim.core.quant_service.modelslim_convert.virtual_module import create_model_free_module

        return create_model_free_module(
            module_path=self.module_path,
            tensor_bindings=self.tensor_bindings,
            source_ir=self.source_ir,
            target_ir=self.target_ir,
        )


@dataclass
class RoutedTask:
    """IR task plus resolved processor route."""

    task: IRTask
    route: list[TransformEdge]
    route_ir_names: list[IRKind]


@dataclass
class IRResult:
    """Output of one IR task after transform chain."""

    module_path: str
    final_ir: IRKind
    module: nn.Module | None = None
    state_dict: dict[str, Any] | None = None
    tensor_file_ref: str | None = None
    loss_level: str = "lossy"
    route_ir_names: list[IRKind] = field(default_factory=list)

    def materialize_to_module(self, target: nn.Module) -> None:
        """Copy weights/IR fields from result into an existing virtual-tree module."""
        if self.module is None and self.state_dict is None:
            raise ValueError(f"IRResult for {self.module_path} has no payload")
        if self.module is not None:
            target.load_state_dict(self.module.state_dict(), strict=False)
        elif self.state_dict is not None:
            target.load_state_dict(self.state_dict, strict=False)
