#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint selection strategies for TLQ block training."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from msmodelslim.processor.trainable_linear_quant.api.train_config import BlockTrainConfig
    from msmodelslim.processor.trainable_linear_quant.core.install.ops.base import TLQOp


@dataclass(frozen=True)
class BlockTrainResult:
    """Summary of a completed (or skipped) block training run."""

    best_iter: int
    last_saved_iter: int
    init_loss: float
    final_loss: float
    completed_iters: int
    early_stopped: bool
    skipped_training: bool = False


@dataclass(frozen=True)
class CheckpointIterView:
    """Per-iter checkpoint decision and metrics for logging."""

    should_save: bool
    avg_loss: float
    best_loss: float
    init_loss: Optional[float] = None
    should_stop: bool = False


def save_tlq_checkpoint(tlq_ops: Sequence[TLQOp]) -> None:
    for op in tlq_ops:
        op.save_best_params()


class CheckpointSelector(ABC):
    """Select when to snapshot TLQ op trainable parameters during block training."""

    def __init__(
        self,
        *,
        iters: int,
        dynamic_max_gap: int = -1,
    ) -> None:
        self._iters = iters
        self._dynamic_max_gap = dynamic_max_gap
        self._last_best_iter = 0
        self._last_saved_iter = -1
        self._best_loss = torch.finfo(torch.float).max
        self._init_loss: Optional[float] = None

    @classmethod
    def from_config(cls, config: BlockTrainConfig) -> CheckpointSelector:
        common = {
            "iters": config.resolved_iters(),
            "dynamic_max_gap": config.dynamic_max_gap,
        }
        if config.not_use_best_mse:
            return LastIterSelector(**common)
        if config.enable_ema_loss:
            return EmaCheckpointSelector(
                ema_beta=config.ema_beta,
                ema_window_size=config.ema_window_size,
                **common,
            )
        return MinLossCheckpointSelector(
            gradient_accumulate_steps=config.gradient_accumulate_steps,
            **common,
        )

    @property
    def last_saved_iter(self) -> int:
        return self._last_saved_iter

    def after_forward(self, iter_idx: int, mean_loss: float) -> CheckpointIterView:
        """Evaluate checkpoint after forward/backward, before ``optimizer.step``."""
        saved = False
        init_loss: Optional[float] = None

        if iter_idx == 0:
            init_loss = mean_loss
            self._init_loss = mean_loss
            saved = self._save(iter_idx)
            self._on_iter_zero(mean_loss)

        saved = self._maybe_save_after_forward(iter_idx, mean_loss) or saved
        avg_loss = self._current_avg_loss(mean_loss)
        should_stop = self._should_early_stop(iter_idx)

        return CheckpointIterView(
            should_save=saved,
            avg_loss=avg_loss,
            best_loss=self._best_loss,
            init_loss=init_loss,
            should_stop=should_stop,
        )

    def after_optimizer_step(self, iter_idx: int) -> bool:
        """Optional save hook after ``optimizer.step`` (last-iter strategy)."""
        return False

    def build_result(
        self,
        *,
        last_mean_loss: float,
        early_stopped: bool = False,
        completed_iters: Optional[int] = None,
    ) -> BlockTrainResult:
        init_loss = self._init_loss if self._init_loss is not None else last_mean_loss
        return BlockTrainResult(
            best_iter=self._resolve_best_iter(),
            last_saved_iter=self._last_saved_iter,
            init_loss=init_loss,
            final_loss=self._resolve_final_loss(last_mean_loss),
            completed_iters=completed_iters if completed_iters is not None else self._iters,
            early_stopped=early_stopped,
        )

    def _save(self, iter_idx: int) -> bool:
        self._last_saved_iter = iter_idx
        return True

    def _should_early_stop(self, iter_idx: int) -> bool:
        if self._dynamic_max_gap <= 0:
            return False
        return iter_idx - self._last_best_iter >= self._dynamic_max_gap

    @abstractmethod
    def _on_iter_zero(self, mean_loss: float) -> None:
        ...

    @abstractmethod
    def _maybe_save_after_forward(self, iter_idx: int, mean_loss: float) -> bool:
        ...

    @abstractmethod
    def _current_avg_loss(self, mean_loss: float) -> float:
        ...

    @abstractmethod
    def _resolve_best_iter(self) -> int:
        ...

    @abstractmethod
    def _resolve_final_loss(self, last_mean_loss: float) -> float:
        ...


class EmaCheckpointSelector(CheckpointSelector):
    def __init__(
        self,
        *,
        iters: int,
        ema_beta: float,
        ema_window_size: int,
        dynamic_max_gap: int = -1,
    ) -> None:
        super().__init__(iters=iters, dynamic_max_gap=dynamic_max_gap)
        self._ema_beta = ema_beta
        self._loss_history: Deque[float] = deque(maxlen=ema_window_size)

    def _on_iter_zero(self, mean_loss: float) -> None:
        self._best_loss = mean_loss

    def _maybe_save_after_forward(self, iter_idx: int, mean_loss: float) -> bool:
        self._loss_history.append(mean_loss)
        avg_loss = sum(self._loss_history) / len(self._loss_history)
        if avg_loss < self._best_loss:
            self._best_loss = (
                self._ema_beta * self._best_loss + (1.0 - self._ema_beta) * avg_loss
            )
            self._last_best_iter = iter_idx
            self._save(iter_idx)
            return True
        return False

    def _current_avg_loss(self, mean_loss: float) -> float:
        if not self._loss_history:
            return mean_loss
        return sum(self._loss_history) / len(self._loss_history)

    def _resolve_best_iter(self) -> int:
        return self._last_best_iter

    def _resolve_final_loss(self, last_mean_loss: float) -> float:
        _ = last_mean_loss
        return self._best_loss


class MinLossCheckpointSelector(CheckpointSelector):
    def __init__(
        self,
        *,
        iters: int,
        gradient_accumulate_steps: int,
        dynamic_max_gap: int = -1,
    ) -> None:
        super().__init__(iters=iters, dynamic_max_gap=dynamic_max_gap)
        self._gas = max(gradient_accumulate_steps, 1)

    def _on_iter_zero(self, mean_loss: float) -> None:
        _ = mean_loss

    def _maybe_save_after_forward(self, iter_idx: int, mean_loss: float) -> bool:
        total_loss = mean_loss * self._gas
        if total_loss < self._best_loss:
            self._best_loss = total_loss
            self._last_best_iter = iter_idx
            self._save(iter_idx)
            return True
        return False

    def _current_avg_loss(self, mean_loss: float) -> float:
        return mean_loss

    def _resolve_best_iter(self) -> int:
        return self._last_best_iter

    def _resolve_final_loss(self, last_mean_loss: float) -> float:
        _ = last_mean_loss
        return self._best_loss


class LastIterSelector(CheckpointSelector):
    """Save init checkpoint at iter 0 and live params after the final optimizer step."""

    def _on_iter_zero(self, mean_loss: float) -> None:
        _ = mean_loss

    def _maybe_save_after_forward(self, iter_idx: int, mean_loss: float) -> bool:
        _ = iter_idx, mean_loss
        return False

    def _current_avg_loss(self, mean_loss: float) -> float:
        return mean_loss

    def after_optimizer_step(self, iter_idx: int) -> bool:
        if iter_idx == self._iters - 1:
            self._save(iter_idx)
            return True
        return False

    def _resolve_best_iter(self) -> int:
        return self._iters - 1

    def _resolve_final_loss(self, last_mean_loss: float) -> float:
        return last_mean_loss

    def _should_early_stop(self, iter_idx: int) -> bool:
        _ = iter_idx
        return False


def build_skipped_train_result() -> BlockTrainResult:
    return BlockTrainResult(
        best_iter=0,
        last_saved_iter=0,
        init_loss=0.0,
        final_loss=0.0,
        completed_iters=0,
        early_stopped=False,
        skipped_training=True,
    )


__all__ = [
    "BlockTrainResult",
    "CheckpointIterView",
    "CheckpointSelector",
    "EmaCheckpointSelector",
    "LastIterSelector",
    "MinLossCheckpointSelector",
    "build_skipped_train_result",
    "save_tlq_checkpoint",
]
