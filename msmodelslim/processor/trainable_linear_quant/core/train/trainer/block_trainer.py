#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Thin block-level trainer orchestration for trainable linear quant."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from torch import nn

from msmodelslim.processor.trainable_linear_quant.api.train_config import BlockTrainConfig
from msmodelslim.processor.trainable_linear_quant.pipeline.runtime.data import TLQBlockDataHandler, BlockInput, BlockOutput
from ..sign_sgd import SignSGD
from .checkpoint import (
    BlockTrainResult,
    CheckpointSelector,
    build_skipped_train_result,
    save_tlq_checkpoint,
)
from .logging import log_iter_checkpoint, log_skipped_training, log_training_complete
from .loss_evaluator import BlockLossEvaluator
from msmodelslim.processor.trainable_linear_quant.core.install.ops.base import TLQOp
from msmodelslim.utils.seed import seed_all

_BATCH_SIZE = 1
_TRAIN_SEED = 42


class TrainableLinearQuantBlockTrainer:
    """块级量化参数优化训练（trainable linear quant 路径）。"""

    def __init__(
        self,
        config: BlockTrainConfig,
        data_handler: TLQBlockDataHandler,
        *,
        lr_scheduler=None,
    ) -> None:
        if data_handler is None:
            raise ValueError("data_handler is required for TrainableLinearQuantBlockTrainer")
        self._config = config
        self._data_handler = data_handler
        self._lr_scheduler = lr_scheduler
        self._loss_evaluator = BlockLossEvaluator.from_config(
            data_handler,
            config,
            batch_size=_BATCH_SIZE,
        )

    @property
    def config(self) -> BlockTrainConfig:
        return self._config

    @property
    def data_handler(self) -> TLQBlockDataHandler:
        return self._data_handler

    @property
    def lr(self) -> float:
        return self._config.resolved_lr()

    @property
    def lr_multiplier(self) -> float:
        return self._config.lr_multiplier

    @property
    def loss_scale(self) -> float:
        return self._config.loss_scale

    @property
    def ema_window_size(self) -> int:
        return self._config.ema_window_size

    @staticmethod
    def get_optimizer():
        return SignSGD

    @staticmethod
    def step(optimizer, lr_schedule) -> None:
        optimizer.step()
        optimizer.zero_grad()
        lr_schedule.step()

    @torch.enable_grad()
    def train_block(
        self,
        block: nn.Module,
        all_datas: List[BlockInput],
        float_output: List[BlockOutput],
        device: Union[str, torch.device],
        optimizer_param_groups: List[Dict[str, Any]],
        tlq_ops: Sequence[TLQOp],
        *,
        block_name: Optional[str] = None,
    ) -> BlockTrainResult:
        seed_all(_TRAIN_SEED)
        prev_deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            if self._config.iters == 0:
                save_tlq_checkpoint(tlq_ops)
                log_skipped_training(block_name=block_name)
                return build_skipped_train_result()

            iters = self._config.resolved_iters()
            selector = CheckpointSelector.from_config(self._config)
            optimizer = self.get_optimizer()(
                optimizer_param_groups,
                lr=self._config.effective_optimizer_lr(),
                weight_decay=0,
            )
            if self._lr_scheduler is None:
                lr_schedule = torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=1.0,
                    end_factor=0.0,
                    total_iters=iters,
                )
            else:
                lr_schedule = copy.deepcopy(self._lr_scheduler)

            nsamples = len(all_datas)
            gas = max(self._config.gradient_accumulate_steps, 1)
            samples_per_iter = min(nsamples, _BATCH_SIZE * gas)

            early_stopped = False
            last_mean_loss = 0.0
            completed_iters = 0

            for i in range(iters):
                indices = torch.randperm(nsamples)[:samples_per_iter]

                if i == 0:
                    optimizer.zero_grad(set_to_none=True)

                last_mean_loss = self._loss_evaluator.eval_and_backward(
                    block,
                    all_datas,
                    float_output,
                    device,
                    indices,
                )

                view = selector.after_forward(i, last_mean_loss)
                log_iter_checkpoint(
                    block_name=block_name,
                    iter_idx=i,
                    mean_loss=last_mean_loss,
                    view=view,
                )
                if view.should_save:
                    save_tlq_checkpoint(tlq_ops)

                if view.should_stop:
                    early_stopped = True
                    completed_iters = i + 1
                    break

                self.step(optimizer, lr_schedule)

                if selector.after_optimizer_step(i):
                    save_tlq_checkpoint(tlq_ops)

                completed_iters = i + 1

            result = selector.build_result(
                last_mean_loss=last_mean_loss,
                early_stopped=early_stopped,
                completed_iters=completed_iters,
            )
            log_training_complete(
                result,
                selector,
                block_name=block_name,
                not_use_best_mse=self._config.not_use_best_mse,
            )
            return result
        finally:
            torch.use_deterministic_algorithms(prev_deterministic)


__all__ = ["TrainableLinearQuantBlockTrainer"]
