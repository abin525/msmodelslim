#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Build TLQ block training context (trainer + optimizer param groups)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Set

import torch

from msmodelslim.processor.trainable_linear_quant.api.train_config import BlockTrainConfig
from msmodelslim.processor.trainable_linear_quant.core.install.ops.base import TLQOp
from msmodelslim.processor.trainable_linear_quant.core.train.trainer import TrainableLinearQuantBlockTrainer
from msmodelslim.processor.trainable_linear_quant.pipeline.runtime.context import BlockTLQContext
from msmodelslim.processor.trainable_linear_quant.pipeline.runtime.data import TLQBlockDataHandler


def build_optimizer_param_groups(
    ops: List[TLQOp],
    *,
    global_lr: float,
    lr_multiplier: float,
) -> List[Dict[str, Any]]:
    buckets: Dict[float, List[torch.nn.Parameter]] = defaultdict(list)
    seen: Set[int] = set()
    for op in ops:
        lr = getattr(op.config, "lr", None) or global_lr
        for p in op.train_params.values():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            buckets[float(lr)].append(p)
    if not buckets:
        return [{"params": []}]
    if len(buckets) == 1:
        lr = next(iter(buckets))
        params = buckets[lr]
        if abs(lr - global_lr) < 1e-12:
            groups: List[Dict[str, Any]] = [{"params": params}]
        else:
            groups = [{"params": params, "lr": lr}]
    else:
        groups = [{"params": buckets[lr], "lr": lr} for lr in sorted(buckets)]
    scaled: List[Dict[str, Any]] = []
    for g in groups:
        if "lr" in g:
            scaled.append({**g, "lr": g["lr"] * lr_multiplier})
        else:
            scaled.append(g)
    return scaled


@dataclass
class TLQTrainingContext:
    trainer: TrainableLinearQuantBlockTrainer
    tlq_ops: List[TLQOp]
    optimizer_param_groups: List[Dict[str, Any]]


def build_training_context(
    ctx: BlockTLQContext,
    config: BlockTrainConfig,
    data_handler: TLQBlockDataHandler,
) -> TLQTrainingContext:
    """Assemble trainer and optimizer inputs for one block training run."""
    ops = ctx.require_ops()
    return TLQTrainingContext(
        trainer=TrainableLinearQuantBlockTrainer(config, data_handler),
        tlq_ops=ops,
        optimizer_param_groups=build_optimizer_param_groups(
            ops,
            global_lr=config.resolved_lr(),
            lr_multiplier=config.lr_multiplier,
        ),
    )


__all__ = [
    "TLQTrainingContext",
    "build_optimizer_param_groups",
    "build_training_context",
]
