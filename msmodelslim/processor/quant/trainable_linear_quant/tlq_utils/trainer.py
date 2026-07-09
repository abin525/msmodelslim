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

from .loss_functions import (
    TLQLossType,
    get_elementwise_loss_fn,
    loss_tensor_pairs,
    masked_mean_loss,
)
from .sign_sgd import SignSGD
from .train_ops.base import TLQOp
from ..data_handler import TLQBlockDataHandler, BlockInput, BlockOutput
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.seed import seed_all

_TLQ_LOG_INTERVAL = 5


def _should_log_tlq_iter(iter_idx: int, *, saved: bool) -> bool:
    """每 ``_TLQ_LOG_INTERVAL`` iter 或 checkpoint 保存时打印。"""
    if saved:
        return True
    return iter_idx % _TLQ_LOG_INTERVAL == 0


def _param_stats_dbg(tensor: torch.Tensor) -> str:
    s = tensor.detach().float().reshape(-1).cpu()
    return f"min={float(s.min()):.4g},max={float(s.max()):.4g},mean={float(s.mean()):.4g}"


def _checkpoint_params(op: TLQOp) -> Dict[str, torch.Tensor]:
    """部署将使用的 checkpoint 参数（``best_params`` 优先）。"""
    if op.best_params is not None:
        return op.best_params
    return {k: v.detach() for k, v in op.train_params.items()}


@torch.no_grad()
def _log_tlq_checkpoint_params(tlq_ops: Sequence[TLQOp], checkpoint_iter: int) -> None:
    """训练结束：打印将 deploy 的 minmax_tune / round_tune checkpoint 参数统计。"""
    for op in sorted(tlq_ops, key=lambda o: o.op_id):
        kind = getattr(op.config, "type", "")
        if kind not in ("minmax_tune", "round_tune"):
            continue
        params = _checkpoint_params(op)
        if kind == "minmax_tune":
            parts = [f"{k}({_param_stats_dbg(v)})" for k, v in sorted(params.items())]
            get_logger().info(
                "[tlq_checkpoint] iter=%d %s minmax_tune %s",
                checkpoint_iter,
                op.op_id.rsplit(".", 1)[0],
                " ".join(parts),
            )
        else:
            v = params.get("value")
            if v is None:
                continue
            get_logger().info(
                "[tlq_checkpoint] iter=%d %s round_tune value(%s)",
                checkpoint_iter,
                op.op_id.rsplit(".", 1)[0],
                _param_stats_dbg(v),
            )


def _log_tlq_debug(tlq_ops: Sequence[TLQOp], iter_idx: int, *, post: bool = False) -> None:
    """ffn.0 上 smooth_scale vs max_scale 对照（pre=grad，post=live）。"""
    for op in tlq_ops:
        kind = getattr(op.config, "type", "")
        if "ffn.0" not in op.op_id or kind not in ("trainable_smooth", "minmax_tune"):
            continue
        p = next(iter(op.train_params.values()))
        if post:
            s = p.detach().float().reshape(-1).cpu()
            get_logger().info(
                "[tlq_debug] iter=%d post %s live(min=%.4g,max=%.4g,mean=%.4g)",
                iter_idx, kind, float(s.min()), float(s.max()), float(s.mean()),
            )
        else:
            g = p.grad
            gn = -1.0 if g is None else float(g.norm())
            get_logger().info("[tlq_debug] iter=%d pre %s grad_norm=%.4g", iter_idx, kind, gn)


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
        loss_type: TLQLossType = "l1",
    ):
        self.enable_quanted_input = enable_quanted_input
        self.enable_ema_loss = enable_ema_loss
        self.iters = iters
        if self.iters < 0:
            self.iters = 200
        if self.iters == 0:
            self.lr = 5e-3
        else:
            self.lr = lr or (1.0 / self.iters)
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
        self.loss_type = loss_type
        self._elementwise_loss_fn = get_elementwise_loss_fn(loss_type)

    @staticmethod
    def get_optimizer():
        return SignSGD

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

    def _iter_mean_loss(
        self,
        block: nn.Module,
        all_datas: List[BlockInput],
        float_output: List[BlockOutput],
        device: str,
        indices: torch.Tensor,
        *,
        backward: bool,
    ) -> float:
        """在 ``indices`` 上计算 mean block loss；``backward=True`` 时累加梯度。"""
        gas = max(self.gradient_accumulate_steps, 1)
        total_loss = 0.0
        ctx = torch.enable_grad() if backward else torch.no_grad()
        with ctx:
            for s in range(self.gradient_accumulate_steps):
                step_idx = indices[s * self.batch_size : (s + 1) * self.batch_size]
                if len(step_idx) == 0:
                    step_idx = indices[:1]

                batched = self.handler.batch_inputs([all_datas[j] for j in step_idx])
                args, kwargs = batched
                current_output_raw = float_output[step_idx[0]]

                input_hidden = self.handler.extract_input_hidden_states(batched)
                if input_hidden.device != torch.device(device):
                    args = tuple(self.to_device(a, device) if isinstance(a, torch.Tensor) else a for a in args)
                    kwargs = self.to_device(kwargs, device)

                device_type = torch.device(device).type
                if self.amp:
                    with autocast(device_type=device_type, dtype=self.amp_dtype):  # pragma: no cover
                        output_q_raw = block(*args, **kwargs)
                else:
                    output_q_raw = block(*args, **kwargs)
                output_q_raw = self.to_device(output_q_raw, device)
                current_output_raw = self.to_device(current_output_raw, device)

                tensor_pairs = loss_tensor_pairs(self.handler, output_q_raw, current_output_raw)
                loss_mask = self.handler.get_loss_mask(
                    batched,
                    tensor_pairs[0][0],
                )

                loss = None
                for output_q, current_output in tensor_pairs:
                    if self.amp:
                        with autocast(device_type=device.split(":")[0], dtype=self.amp_dtype):
                            elem_loss = self._elementwise_loss_fn(output_q, current_output)
                    else:
                        elem_loss = self._elementwise_loss_fn(
                            output_q.to(torch.float32),
                            current_output.to(torch.float32),
                        )
                    pair_loss = masked_mean_loss(elem_loss, loss_mask)
                    loss = pair_loss if loss is None else loss + pair_loss
                loss = loss / len(tensor_pairs)

                if backward:
                    self.scale_loss_and_backward(loss)
                total_loss += loss.detach().item() if not backward else loss.item()
        return total_loss / gas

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
        prev_deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            seed_all(42)
            torch.use_deterministic_algorithms(True)
            if self.iters == 0:
                self._save_best_params(tlq_ops)
                get_logger().info("Training skipped (iters=0), using initialized parameters")
                return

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
            gas = max(self.gradient_accumulate_steps, 1)
            last_best_iter = 0
            last_saved_iter = -1
            best_loss = torch.finfo(torch.float).max
            ema_beta = 0.7
            window_size = 5
            loss_history = deque(maxlen=window_size)

            for i in range(self.iters):
                indices = torch.randperm(nsamples)[:samples_per_iter]
                if i == 0:
                    optimizer.zero_grad(set_to_none=True)

                mean_loss = self._iter_mean_loss(
                    block, all_datas, float_output, device, indices, backward=True
                )
                saved_this_iter = False
                avg_loss = mean_loss

                if i == 0:
                    init_loss = mean_loss
                    self._save_best_params(tlq_ops)
                    last_saved_iter = 0
                    saved_this_iter = True
                    if self.enable_ema_loss:
                        best_loss = mean_loss

                if self.enable_ema_loss:
                    loss_history.append(mean_loss)
                    avg_loss = sum(loss_history) / len(loss_history)
                    if not self.not_use_best_mse and avg_loss < best_loss:
                        best_loss = ema_beta * best_loss + (1 - ema_beta) * avg_loss
                        self._save_best_params(tlq_ops)
                        last_best_iter = i
                        last_saved_iter = i
                        saved_this_iter = True
                elif not self.not_use_best_mse:
                    total_loss = mean_loss * gas
                    if total_loss < best_loss:
                        best_loss = total_loss
                        self._save_best_params(tlq_ops)
                        last_best_iter = i
                        last_saved_iter = i
                        saved_this_iter = True

                log_this_iter = _should_log_tlq_iter(i, saved=saved_this_iter)
                if log_this_iter:
                    _log_tlq_debug(tlq_ops, i)

                if not self.not_use_best_mse:
                    if 0 < self.dynamic_max_gap <= i - last_best_iter:
                        break

                self.step(optimizer, lr_schedule)

                if self.not_use_best_mse and i == self.iters - 1:
                    self._save_best_params(tlq_ops)
                    last_saved_iter = i
                    saved_this_iter = True

                if log_this_iter:
                    _log_tlq_debug(tlq_ops, i, post=True)
                    get_logger().info(
                        "[tlq_train] iter=%d/%d mean_loss=%.6f avg_loss=%.6f best=%.6f save=%s",
                        i,
                        self.iters - 1,
                        mean_loss,
                        avg_loss,
                        best_loss,
                        "yes" if saved_this_iter else "no",
                    )

            best_iter = self.iters - 1 if self.not_use_best_mse else last_best_iter
            last_loss = best_loss if not self.not_use_best_mse else mean_loss
            suffix = " (last iter after step)" if self.not_use_best_mse else ""

            get_logger().info(
                f"Training completed for block{suffix}, "
                f"loss iter 0: {init_loss:.6f} -> iter {best_iter}: {last_loss:.6f} "
                f"(checkpoint saved at iter {last_saved_iter})"
            )
            _log_tlq_checkpoint_params(tlq_ops, last_saved_iter)
        finally:
            torch.use_deterministic_algorithms(prev_deterministic)

    def to_device(self, inputs, device=torch.device("cpu")):
        if inputs is None:
            return None
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        if isinstance(inputs, torch.Tensor):
            if inputs.device.type == dev.type and inputs.device.index == dev.index:
                return inputs
            return inputs.to(dev)
        if isinstance(inputs, dict):
            return {k: self.to_device(v, device) for k, v in inputs.items()}
        if isinstance(inputs, (list, tuple)):
            if len(inputs) > 0:
                return type(inputs)(self.to_device(inp, device) for inp in inputs)
        return inputs
