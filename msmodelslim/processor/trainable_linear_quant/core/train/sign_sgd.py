#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight SignSGD: θ ← θ - lr * sign(g).

Behavior aligns with AutoRound's SignSGD under the default path
(momentum=0, weight_decay=0). Slim reimplementation for TLQ — not a
verbatim copy of AutoRound or ``torch.optim.SGD``.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Union

import torch
from torch.optim.optimizer import Optimizer


class SignSGD(Optimizer):
    """Sign stochastic gradient descent.

    Args:
        params: Iterable of parameters or param-group dicts.
        lr: Learning rate (per-coordinate step size is ±lr).
    """

    def __init__(
        self,
        params: Iterable[Union[torch.Tensor, dict[str, Any]]],
        lr: float,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        super().__init__(params, dict(lr=lr))

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[float]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.add_(p.grad.sign(), alpha=-lr)

        return loss
