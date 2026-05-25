#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Literal, Optional

import torch
from pydantic import Field
from torch import nn

from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.plugin import register_plugin

from ..op_install import TLQOpInstallSpec
from ..kernels.base import FakeQuantStage
from ..kernels.context import FakeQuantPatch, FakeQuantPipelineContext

from .base import TLQOp, TLQOpConfig


def _single_linear_path(op_install: TLQOpInstallSpec) -> str:
    if op_install.subgraph_type != "linear" or len(op_install.target_modules) != 1:
        raise UnsupportedError("MinmaxTuneOp requires a single linear target")
    return next(iter(op_install.target_modules))


class MinmaxTuneOpConfig(TLQOpConfig):
    type: Literal["minmax_tune"] = Field(default="minmax_tune", description="插件类型：minmax_tune")
    lr: Optional[float] = Field(default=None, gt=0.0)


class MinmaxTuneOp(TLQOp):
    MIN_KEY = "min_scale"
    MAX_KEY = "max_scale"

    SUPPORTED_SUBGRAPH_TYPES = ("linear",)

    def __init__(
        self,
        config: MinmaxTuneOpConfig,
        op_install: TLQOpInstallSpec,
        **kwargs: Any,
    ) -> None:
        self.layer_path = _single_linear_path(op_install)
        super().__init__(config, op_install, **kwargs)
        self.op_id = f"{self.layer_path}.{config.type}"
        self.init_params()

    def init_params(self) -> None:
        weight = self.target_modules[self.layer_path].orig_layer.weight
        shape = (1,) if weight.dim() < 2 else (weight.shape[0],)
        dev = weight.device
        self._min_scale = nn.Parameter(
            torch.ones(shape, dtype=torch.float32, device=dev), requires_grad=True
        )
        self._max_scale = nn.Parameter(
            torch.ones(shape, dtype=torch.float32, device=dev), requires_grad=True
        )

    def bind(self) -> None:
        wrapper = self.target_modules[self.layer_path]
        wrapper.register_train_op(self, side="weight")
        wrapper.w_kernel.listen(
            FakeQuantStage.BEFORE_QPARAM, self._on_before_qparam, op_id=self.op_id
        )

    def unbind(self) -> None:
        self.target_modules[self.layer_path].w_kernel.unlisten(self.op_id)

    @property
    def train_params(self) -> dict[str, torch.Tensor]:
        return {self.MIN_KEY: self._min_scale, self.MAX_KEY: self._max_scale}

    def _on_before_qparam(self, ctx: FakeQuantPipelineContext) -> Optional[FakeQuantPatch]:
        if ctx.min_val is None or ctx.max_val is None:
            return None
        min_scale = self._clamped_scale(ctx, self.MIN_KEY, default=1.0)
        max_scale = self._clamped_scale(ctx, self.MAX_KEY, default=1.0)
        return FakeQuantPatch(
            min_abs=-(ctx.min_val * min_scale),
            max_abs=ctx.max_val * max_scale,
        )

    @staticmethod
    def _clamped_scale(ctx: FakeQuantPipelineContext, key: str, *, default: float) -> torch.Tensor | float:
        if key not in ctx.train_tensors:
            return default
        t = ctx.train_tensors[key]
        if isinstance(t, torch.nn.Parameter):
            t.data.clamp_(0.0, 1.0)
            return t
        if isinstance(t, torch.Tensor):
            return t.clamp(0.0, 1.0)
        return t


def _get_minmax_tune_tlq_op_plugin():
    return MinmaxTuneOpConfig, MinmaxTuneOp


register_plugin(_get_minmax_tune_tlq_op_plugin)
