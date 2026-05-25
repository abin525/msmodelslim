#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2023 Intel Corporation
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""TrainableLinearQuantWrapper：持有 x/w 伪量化 Kernel，不含 Op 逻辑。"""

from __future__ import annotations

from typing import Dict, List, Literal, TYPE_CHECKING

import torch
from torch import nn
from torch.functional import F

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.ir.qal import QDType, QStorage

from .kernels import FakeQuantOptions, create_tlq_kernel, ensure_tlq_kernel_registered

if TYPE_CHECKING:
    from .train_ops.base import TLQOp

TrainTensorSide = Literal["act", "weight"]

_DEFAULT_ACT_BITS = 16


def linear_qconfig_should_quantize(q: LinearQConfig) -> bool:
    threshold = 8
    wbits = _qdtype_bitwidth(q.weight.dtype, default=8)
    abits = _qdtype_bitwidth(q.act.dtype, default=_DEFAULT_ACT_BITS)
    return wbits <= threshold or abits <= threshold


def _qdtype_bitwidth(dtype: QDType, default: int) -> int:
    name = dtype.name.lower()
    if name == "int8":
        return 8
    if name == "int4":
        return 4
    return default


def _needs_act_fake_quant(act_qconfig: QConfig) -> bool:
    if QDType(act_qconfig.dtype) == QDType.FLOAT:
        return False
    if act_qconfig.method == "none":
        return False
    return True


def validate_trainable_linear_qconfig(q: LinearQConfig) -> None:
    ensure_tlq_kernel_registered(q.weight, role="weight")
    if _needs_act_fake_quant(q.act):
        ensure_tlq_kernel_registered(q.act, role="act")


class TrainableLinearQuantWrapper(nn.Module):
    """可训练 Linear 包装：通过 ``w_kernel`` / ``x_kernel`` 执行伪量化。"""

    def __init__(
        self,
        orig_layer: nn.Module,
        linear_qconfig: LinearQConfig,
    ) -> None:
        super().__init__()
        validate_trainable_linear_qconfig(linear_qconfig)
        self.orig_layer = orig_layer
        self.config = linear_qconfig
        self.layer_path = ""
        self._act_train_ops: List[TLQOp] = []
        self._weight_train_ops: List[TLQOp] = []

        self.w_kernel = create_tlq_kernel(linear_qconfig.weight, side="weight")
        self.x_kernel = None
        if _needs_act_fake_quant(linear_qconfig.act):
            self.x_kernel = create_tlq_kernel(linear_qconfig.act, side="act")

    def register_train_op(self, op: TLQOp, *, side: TrainTensorSide | Literal["both"] = "both") -> None:
        if side in ("act", "both"):
            if op not in self._act_train_ops:
                self._act_train_ops.append(op)
        if side in ("weight", "both"):
            if op not in self._weight_train_ops:
                self._weight_train_ops.append(op)

    def _collect_train_params(self, side: TrainTensorSide) -> Dict[str, torch.Tensor]:
        """合并本 side 已注册 Op 的 ``train_params``，供 kernel ``FakeQuantOptions`` 使用。"""
        ops = self._act_train_ops if side == "act" else self._weight_train_ops
        merged: Dict[str, torch.Tensor] = {}
        for op in ops:
            merged.update(op.train_params)
        return merged

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.orig_layer._forward_pre_hooks:
            for hook in self.orig_layer._forward_pre_hooks.values():
                x = hook(self.orig_layer, (x,))[0]

        train_tensors_act = self._collect_train_params("act")
        with QStorage.set_value_float_type(x.dtype):
            if self.x_kernel is not None:
                x = self.x_kernel.fake_quantize(
                    x,
                    FakeQuantOptions(train_tensors=train_tensors_act),
                ).tensor

            weight = self.w_kernel.fake_quantize(
                self.orig_layer.weight,
                FakeQuantOptions(train_tensors=self._collect_train_params("weight")),
            ).tensor

        return F.linear(x, weight, self.orig_layer.bias)

    def unwrapper(self) -> nn.Module:
        """用 Op 已 commit 的 ``train_params`` 做 weight 伪量化并写回 ``orig_layer``。"""
        result = self.w_kernel.fake_quantize(
            self.orig_layer.weight,
            FakeQuantOptions(
                train_tensors=self._collect_train_params("weight"),
                return_integer=True,
            ),
        )
        layer = self.orig_layer
        layer.weight.data.copy_(result.tensor)
        layer.scale = result.scale
        layer.zp = result.offset
        layer.weight_qconfig = self.config.weight
        layer.act_qconfig = self.config.act
        return layer


__all__ = [
    "TrainableLinearQuantWrapper",
    "linear_qconfig_should_quantize",
    "validate_trainable_linear_qconfig",
]
