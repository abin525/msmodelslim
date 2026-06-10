#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2023 Intel Corporation
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
# SPDX-License-Identifier: Apache-2.0
import copy
from collections import deque, UserDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import autocast
from torch import nn

from .sign_sgd import SignSGD
from .train_ops.base import TLQOp
from ..data_handler import TLQBlockDataHandler, BlockInput
from msmodelslim.utils.logging import get_logger


class TrainableLinearQuantBlockTrainer:
    """块级量化参数优化训练（trainable linear quant 路径）。"""

    def __init__(
            self,
            batch_size: int = 1,
            iters: int = 2,
            enable_quanted_input: bool = True,
            enable_ema_loss: bool = True,
            lr: float = None,
            sampler: str = 'rand',
            seqlen: int = 2048,
            gradient_accumulate_steps: int = 1,
            batch_dim: int = 0,
            amp: bool = False,
            amp_dtype: torch.dtype = torch.float16,
            not_use_best_mse: bool = False,
            dynamic_max_gap: int = -1,
            infer_bs_coeff: int = 1,
            shared_cache_keys: tuple = (),
            lr_scheduler=None,
            handler: Optional[TLQBlockDataHandler] = None,
    ):
        self.enable_quanted_input = enable_quanted_input
        self.enable_ema_loss = enable_ema_loss
        self.iters = iters
        if self.iters < 0:
            self.iters = 200
        if iters == 0:
            self.lr = 5e-3
        else:
            self.lr = lr or (1.0 / self.iters)
        self.iters = iters
        self.batch_size = batch_size
        self.gradient_accumulate_steps = gradient_accumulate_steps
        self.sampler = sampler
        self.seqlen = seqlen
        self.batch_dim = batch_dim
        self.amp = amp
        self.amp_dtype = amp_dtype
        self.not_use_best_mse = not_use_best_mse
        self.dynamic_max_gap = dynamic_max_gap
        self.infer_bs_coeff = infer_bs_coeff
        self.shared_cache_keys = shared_cache_keys
        self.optimizer = self.get_optimizer()
        self.lr_scheduler = lr_scheduler
        self.lr_multiplier = 5
        self.handler = handler

    @staticmethod
    def get_optimizer():
        return SignSGD

    @staticmethod
    def _clean_input_others(input_others: dict) -> None:
        input_others.pop("output_attentions", None)

    @staticmethod
    def scale_loss_and_backward(loss):
        scale_loss = loss * 1000
        scale_loss.backward()
        return scale_loss

    @staticmethod
    def step(optimizer, lr_schedule):
        optimizer.step()
        optimizer.zero_grad()
        lr_schedule.step()

    @staticmethod
    @torch.no_grad()
    def _save_best_params(tlq_ops: Sequence[TLQOp]) -> None:
        for op in tlq_ops:
            op.save_best_params()

    @torch.enable_grad()
    def train_block(
            self,
            block: nn.Module,
            all_datas: List[BlockInput],
            float_output,
            device,
            optimizer_param_groups: List[Dict[str, Any]],
            tlq_ops: Sequence[TLQOp],
    ) -> None:
        optimizer = self.optimizer(
            optimizer_param_groups,
            lr=self.lr * self.lr_multiplier,
            weight_decay=0,
        )

        if self.lr_scheduler is None:
            lr_schedule = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1.0, end_factor=0.0, total_iters=self.iters
            )
        else:
            lr_schedule = copy.deepcopy(self.lr_scheduler)

        nsamples = len(all_datas)
        pick_samples = min(nsamples, self.batch_size * self.gradient_accumulate_steps)
        last_best_iter = 0
        best_loss = torch.finfo(torch.float).max
        num_elm = 1
        whole_indices = torch.randperm(nsamples)[:pick_samples]
        mse_loss = torch.nn.L1Loss(reduction="none")
        init_loss = best_loss
        total_loss = 0.0
        ema_beta = 0.7
        window_size = 5
        loss_history = deque(maxlen=window_size)

        for i in range(self.iters):
            total_loss = 0.0
            if self.sampler == "rand":
                whole_indices = torch.randperm(nsamples)[:pick_samples]
                if self.gradient_accumulate_steps != 1:
                    sampled = [all_datas[j] for j in whole_indices[:1]]
                    current_args, _ = self.handler.batch_inputs(sampled)
                    num_elm = current_args[0].numel() if current_args and isinstance(current_args[0], torch.Tensor) else 1

            for tmp_step in range(self.gradient_accumulate_steps):
                indices = whole_indices[tmp_step * self.batch_size: (tmp_step + 1) * self.batch_size]
                if len(indices) == 0:
                    indices = [0]

                current_output = [float_output[x] for x in indices]
                current_output = torch.cat(current_output, dim=self.batch_dim)
                current_output = self.to_device(current_output, device)

                sampled = [all_datas[j] for j in indices]
                current_args, current_kwargs = self.handler.batch_inputs(sampled)
                self._clean_input_others(current_kwargs)

                if current_args and isinstance(current_args[0], torch.Tensor) and current_args[0].device != device:
                    current_args = tuple(self.to_device(a, device) if isinstance(a, torch.Tensor) else a for a in current_args)
                    current_kwargs = self.to_device(current_kwargs, device)

                if self.amp:
                    with autocast(device_type=device.split(":")[0], dtype=self.amp_dtype):  # pragma: no cover
                        output_q = block(*current_args, **current_kwargs)
                else:
                    output_q = block(*current_args, **current_kwargs)
                output_q = self.handler.extract_hidden_states(output_q)
                output_q = self.to_device(output_q, device)

                if (
                        isinstance(output_q, torch.Tensor)
                        and isinstance(current_output, torch.Tensor)
                        and output_q.dim() == current_output.dim() + 1
                        and output_q.shape[0] == 1
                        and output_q.shape[1:] == current_output.shape
                ):
                    output_q = output_q.squeeze(0)

                if self.amp:
                    with autocast(device_type=device.split(":")[0], dtype=self.amp_dtype):
                        loss = mse_loss(output_q, current_output)
                else:
                    loss = mse_loss(
                        output_q.to(torch.float32), current_output.to(torch.float32)
                    )
                loss_mask = self.handler.get_loss_mask((current_args, current_kwargs), output_q)
                loss = (loss * loss_mask.unsqueeze(-1)).sum() / loss_mask.sum()
                self.scale_loss_and_backward(loss)
                total_loss += loss.item() / num_elm

            if i == 0:
                init_loss = total_loss
                self._save_best_params(tlq_ops)
                if self.enable_ema_loss:
                    best_loss = total_loss / max(self.gradient_accumulate_steps, 1)

            if self.enable_ema_loss:
                total_val = total_loss / self.gradient_accumulate_steps
                loss_history.append(total_val)
                avg_loss = sum(loss_history) / len(loss_history)
                new_best_loss = ema_beta * best_loss + (1 - ema_beta) * avg_loss
                if avg_loss < best_loss:
                    best_loss = new_best_loss
                    if not self.not_use_best_mse:
                        self._save_best_params(tlq_ops)
                        last_best_iter = i
            else:
                if total_loss < best_loss:
                    best_loss = total_loss
                    if not self.not_use_best_mse:
                        self._save_best_params(tlq_ops)
                        last_best_iter = i

            if not self.not_use_best_mse:
                if 0 < self.dynamic_max_gap <= i - last_best_iter:
                    break

            self.step(optimizer, lr_schedule)

            if self.not_use_best_mse and i == self.iters - 1:
                self._save_best_params(tlq_ops)

        last_loss = total_loss
        best_iter = self.iters - 1 if self.not_use_best_mse else self.iters
        if not self.not_use_best_mse:
            last_loss = best_loss
            best_iter = last_best_iter
        elif self.iters > 0:
            last_loss = total_loss / max(self.gradient_accumulate_steps, 1)

        suffix = " (last iter after step)" if self.not_use_best_mse else ""
        get_logger().info(
            f"Training completed for block{suffix}, "
            f"loss iter 0: {init_loss:.6f} -> iter {best_iter}: {last_loss:.6f}"
        )

    def to_device(self, inputs, device=torch.device("cpu")):
        if inputs is None:
            return None
        if isinstance(inputs, torch.Tensor):
            return inputs.to(device)
        if isinstance(inputs, dict) or isinstance(inputs, UserDict):
            for inp in inputs.keys():
                inputs[inp] = self.to_device(inputs[inp], device)
        elif isinstance(inputs, (list, tuple)):
            if len(inputs) == 0:
                return inputs
            inputs_res = [self.to_device(inp, device) for inp in inputs]
            if isinstance(inputs, tuple):
                inputs_res = tuple(inputs_res)
            inputs = inputs_res
        return inputs
