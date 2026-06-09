#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2023 Intel Corporation
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
# SPDX-License-Identifier: Apache-2.0
import copy
from collections import deque
from typing import Any, Dict, List, Sequence

import torch
from torch import autocast
from torch import nn

from .sign_sgd import SignSGD
from .train_ops.base import TLQOp
from ..data_handler import TLQBlockDataHandler, BlockInput, BlockOutput
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.seed import seed_all




class TrainableLinearQuantBlockTrainer:
    """块级量化参数优化训练（trainable linear quant 路径）。"""

    def __init__(
            self,
            batch_size: int = 1,
            iters: int = 2,
            enable_quanted_input: bool = True,
            enable_ema_loss: bool = True,
            lr: float = None,
            gradient_accumulate_steps: int = 1,
            amp: bool = False,
            amp_dtype: torch.dtype = torch.float16,
            not_use_best_mse: bool = False,
            dynamic_max_gap: int = -1,
            lr_scheduler=None,
            handler: TLQBlockDataHandler = None,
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
        self.amp = amp
        self.amp_dtype = amp_dtype
        self.not_use_best_mse = not_use_best_mse
        self.dynamic_max_gap = dynamic_max_gap
        self.optimizer = self.get_optimizer()
        self.lr_scheduler = lr_scheduler
        self.lr_multiplier = 5
        self.handler = handler

    @staticmethod
    def get_optimizer():
        return SignSGD

    @staticmethod
    def _clean_input_others(input_others: dict) -> None:
        """Remove keys not meant for block forward."""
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

    @torch.no_grad()
    def sampling_inputs(self, input_ids, input_others, indices, batch_dim=0, share_cache_keys=()):
        current_input_ids = [input_ids[i] for i in indices]
        current_input_ids = torch.cat(current_input_ids, dim=batch_dim)
        current_input_others = {"positional_inputs": input_others["positional_inputs"]}
        for key in input_others.keys():
            if "positional_inputs" in key:
                continue
            if key not in share_cache_keys and not isinstance(
                    input_others[key], (str, bool, type(None))
            ):
                current_input_others[key] = None
                if input_others[key] is not None:
                    if isinstance(input_others[key], list):
                        if len(input_others[key]) >= max(indices) + 1:
                            current_input_others[key] = [input_others[key][i] for i in indices]
                        else:
                            current_input_others[key] = input_others[key]
                    else:
                        current_input_others[key] = input_others[key]
                    if len(indices) == 1 and isinstance(current_input_others[key], (list, tuple)):
                        current_input_others[key] = current_input_others[key][0]
                    elif len(indices) > 1:
                        try:
                            current_input_others[key] = torch.cat(current_input_others[key], dim=0)
                        except (TypeError, RuntimeError):
                            pass
                        try:
                            current_input_others[key] = torch.cat(current_input_others[key], dim=0)
                        except (TypeError, RuntimeError):
                            pass
            else:
                current_input_others[key] = input_others[key]
        return current_input_ids, current_input_others

    @torch.enable_grad()
    def train_block(
            self,
            block: nn.Module,
            all_datas: List[BlockInput],
            float_output: List[BlockOutput],
            device: str,
            optimizer_param_groups: List[Dict[str, Any]],
            tlq_ops: Sequence[TLQOp],
    ) -> None:
        seed_all(42)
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
        samples_per_iter = min(nsamples, self.batch_size * self.gradient_accumulate_steps)
        last_best_iter = 0
        best_loss = torch.finfo(torch.float).max
        ema_beta = 0.7
        window_size = 5
        loss_history = deque(maxlen=window_size)

        for i in range(self.iters):
            indices = torch.randperm(nsamples)[:samples_per_iter]
            total_loss = 0.0

            for s in range(self.gradient_accumulate_steps):
                step_idx = indices[s * self.batch_size: (s + 1) * self.batch_size]
                if len(step_idx) == 0:
                    step_idx = indices[:1]

                batched = self.handler.batch_inputs([all_datas[j] for j in step_idx])
                args, kwargs = batched
                current_output = self.handler.extract_hidden_states(float_output[step_idx[0]]).to(device)

                input_hidden = self.handler.extract_input_hidden_states(batched)
                if input_hidden.device != torch.device(device):
                    args = tuple(self.to_device(a, device) if isinstance(a, torch.Tensor) else a for a in args)
                    kwargs = self.to_device(kwargs, device)

                device_type = torch.device(device).type
                if self.amp:
                    with autocast(device_type=device_type, dtype=self.amp_dtype):  # pragma: no cover
                        output_q = block(*args, **kwargs)
                else:
                    output_q = block(*args, **kwargs)
                output_q = self.handler.extract_hidden_states(output_q)
                output_q = self.to_device(output_q, device)

                if self.amp:
                    with autocast(device_type=device.split(":")[0], dtype=self.amp_dtype):
                        loss = torch.nn.functional.l1_loss(output_q, current_output, reduction='none')
                else:
                    loss = torch.nn.functional.l1_loss(
                        output_q.to(torch.float32), current_output.to(torch.float32), reduction='none'
                    )
                loss_mask = self.handler.get_loss_mask(batched, output_q)
                loss = (loss * loss_mask.unsqueeze(-1)).sum() / loss_mask.sum() / loss.shape[-1]
                self.scale_loss_and_backward(loss)
                total_loss += loss.item()

            if i == 0:
                init_loss = total_loss
                self._save_best_params(tlq_ops)
                if self.enable_ema_loss:
                    best_loss = total_loss / max(self.gradient_accumulate_steps, 1)

            if self.enable_ema_loss:
                total_val = total_loss / max(self.gradient_accumulate_steps, 1)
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

        best_iter = self.iters - 1 if self.not_use_best_mse else self.iters
        last_loss = best_loss if not self.not_use_best_mse else total_loss / max(self.gradient_accumulate_steps, 1)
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
        if isinstance(inputs, dict):
            for k in inputs:
                if inputs[k] is not None:
                    inputs[k] = self.to_device(inputs[k], device)
        elif isinstance(inputs, (list, tuple)):
            if len(inputs) > 0:
                inputs = type(inputs)(self.to_device(inp, device) for inp in inputs)
        return inputs
