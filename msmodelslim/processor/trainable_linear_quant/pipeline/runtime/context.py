#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Per-block session state for trainable linear quant processing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import torch
from torch import nn

from .data import BlockOutput

if TYPE_CHECKING:
    from msmodelslim.processor.trainable_linear_quant.core.install.ops.base import TLQOp
    from msmodelslim.processor.trainable_linear_quant.core.train.trainer import BlockTrainResult
    from msmodelslim.processor.trainable_linear_quant.core.quant.wrapper import TrainableLinearQuantWrapper
    from ..setup import OpInstallResult


@dataclass
class BlockTLQContext:
    """Single-block session state across preprocess → process → postprocess."""

    block_name: str
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    # Forward captures
    teacher_outputs: List[BlockOutput] = field(default_factory=list)
    pipeline_outputs: List[BlockOutput] = field(default_factory=list)
    train_result: Optional["BlockTrainResult"] = None

    # Block setup (populated during preprocess)
    wrappers_by_path: Dict[str, TrainableLinearQuantWrapper] = field(default_factory=dict)
    ops: List[TLQOp] = field(default_factory=list)
    install_report: Optional[OpInstallResult] = None

    def require_ops(self) -> List[TLQOp]:
        if not self.ops:
            raise RuntimeError(
                f"block {self.block_name!r} has no TLQ ops installed; run preprocess first"
            )
        return self.ops


__all__ = ["BlockTLQContext"]
