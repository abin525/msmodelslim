#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Training logging helpers for TLQ block trainer."""

from __future__ import annotations

import logging
from typing import Optional

from msmodelslim.utils.logging import get_logger

from .checkpoint import BlockTrainResult, CheckpointIterView, CheckpointSelector


def log_iter_checkpoint(
    *,
    block_name: Optional[str],
    iter_idx: int,
    mean_loss: float,
    view: CheckpointIterView,
) -> None:
    logger = get_logger()
    if not logger.isEnabledFor(logging.DEBUG):
        return
    label = block_name or "<unknown>"
    logger.debug(
        "block %s iter %d: loss=%.6f avg=%.6f best=%.6f save=%s stop=%s",
        label,
        iter_idx,
        mean_loss,
        view.avg_loss,
        view.best_loss,
        view.should_save,
        view.should_stop,
    )


def log_training_complete(
    result: BlockTrainResult,
    selector: CheckpointSelector,
    *,
    block_name: Optional[str],
    not_use_best_mse: bool,
) -> None:
    label = block_name or "<unknown>"
    suffix = " (last iter after step)" if not_use_best_mse else ""
    get_logger().info(
        "Training completed for block %s%s: loss iter 0=%.6f -> iter %d=%.6f",
        label,
        suffix,
        result.init_loss,
        result.best_iter,
        result.final_loss,
    )
    if result.early_stopped:
        get_logger().info(
            "block %s early stopped after %d iters (last saved iter %d)",
            label,
            result.completed_iters,
            selector.last_saved_iter,
        )


def log_skipped_training(*, block_name: Optional[str]) -> None:
    label = block_name or "<unknown>"
    get_logger().info(
        "block %s: training skipped (iters=0), using initialized parameters",
        label,
    )


__all__ = [
    "log_iter_checkpoint",
    "log_skipped_training",
    "log_training_complete",
]
