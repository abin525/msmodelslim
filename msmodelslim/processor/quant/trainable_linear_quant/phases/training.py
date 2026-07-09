#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Build TLQ block training context (optimizer param groups + trainer kwargs)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Set

import torch

from ..session.context import BlockTLQContext
from ..session.data import TLQBlockDataHandler
from ..engine.ops.base import TLQOp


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
    tlq_ops: List[TLQOp]
    optimizer_param_groups: List[Dict[str, Any]]
    trainer_kwargs: Dict[str, Any]


class TLQTrainingContextFactory:
    """Assemble training inputs for ``TrainableLinearQuantBlockTrainer``."""

    def __init__(
        self,
        train_config: Any,
        handler: TLQBlockDataHandler,
    ) -> None:
        self._train_config = train_config
        self._handler = handler

    def create(
        self,
        ctx: BlockTLQContext,
        *,
        global_lr: float,
        lr_multiplier: float,
    ) -> TLQTrainingContext:
        ops = ctx.require_ops()
        trainer_kwargs = self._train_config.to_trainer_init_kwargs()
        trainer_kwargs["handler"] = self._handler
        return TLQTrainingContext(
            tlq_ops=ops,
            optimizer_param_groups=build_optimizer_param_groups(
                ops,
                global_lr=global_lr,
                lr_multiplier=lr_multiplier,
            ),
            trainer_kwargs=trainer_kwargs,
        )


__all__ = [
    "TLQTrainingContext",
    "TLQTrainingContextFactory",
    "build_optimizer_param_groups",
]
