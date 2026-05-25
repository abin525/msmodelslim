#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

import torch
from pydantic import Field
from torch import nn

from msmodelslim.ir.qal import QDType
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.plugin import register_plugin

from ..op_install import TLQOpInstallSpec

from ..kernels.base import FakeQuantStage
from ..kernels.context import FakeQuantPatch, FakeQuantPipelineContext

from .base import TLQOp, TLQOpConfig


def _single_linear_path(op_install: TLQOpInstallSpec) -> str:
    if op_install.subgraph_type != "linear" or len(op_install.target_modules) != 1:
        raise UnsupportedError("RoundTuneOp requires a single linear target")
    return next(iter(op_install.target_modules))


class RoundTuneOpConfig(TLQOpConfig):
    type: Literal["round_tune"] = Field(default="round_tune", description="插件类型：round_tune")
    lr: Optional[float] = Field(default=None, gt=0.0)


def _round_ste(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def _clamp_v(v: Any, q_dtype: QDType, max_bound: int) -> Any:
    if not isinstance(v, torch.Tensor):
        return v
    if q_dtype == QDType.INT4:
        return torch.clamp(v, min=-0.5, max=0.5)
    if q_dtype == QDType.INT8:
        return torch.clamp(v, min=-1.0, max=1.0)
    _ = max_bound
    return v


class RoundTuneOp(TLQOp):
    PARAM_KEY = "value"

    SUPPORTED_SUBGRAPH_TYPES = ("linear",)

    def __init__(
        self,
        config: RoundTuneOpConfig,
        op_install: TLQOpInstallSpec,
        **kwargs: Any,
    ) -> None:
        self.layer_path = _single_linear_path(op_install)
        super().__init__(config, op_install, **kwargs)
        self.op_id = f"{self.layer_path}.{config.type}"
        self.init_params()

    def init_params(self) -> None:
        weight = self.target_modules[self.layer_path].orig_layer.weight
        dev = weight.device
        self._value = nn.Parameter(
            torch.zeros(weight.shape, dtype=torch.float32, device=dev), requires_grad=True
        )

    def bind(self) -> None:
        wrapper = self.target_modules[self.layer_path]
        wrapper.register_train_op(self, side="weight")
        wrapper.w_kernel.listen(
            FakeQuantStage.PRE_ROUND, self._on_pre_round, op_id=self.op_id
        )

    def unbind(self) -> None:
        self.target_modules[self.layer_path].w_kernel.unlisten(self.op_id)

    @property
    def train_params(self) -> dict[str, torch.Tensor]:
        return {self.PARAM_KEY: self._value}

    def _on_pre_round(self, ctx: FakeQuantPipelineContext) -> Optional[FakeQuantPatch]:
        if ctx.normed is None:
            raise RuntimeError("RoundTuneOp requires ctx.normed from affine_normalize")

        q_dtype = ctx.q_param.scheme.dtype
        max_bound = self.target_modules[self.layer_path].w_kernel.max_bound(ctx)
        v: Any = ctx.train_tensors.get(self.PARAM_KEY, 0)
        v = _clamp_v(v, q_dtype, max_bound)

        normed = ctx.normed
        if isinstance(v, torch.Tensor) or v not in (0, 0.0, None):
            normed = normed + v

        quantized = _round_ste(normed)
        min_bound = -max_bound - 1
        quantized = quantized.clamp(min=min_bound, max=max_bound)
        return FakeQuantPatch(quantized=quantized)


def _get_round_tune_tlq_op_plugin():
    return RoundTuneOpConfig, RoundTuneOp


register_plugin(_get_round_tune_tlq_op_plugin)
