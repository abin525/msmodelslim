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

from msmodelslim.ir.qal import QDType
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.plugin import register_plugin

from msmodelslim.core.graph.subgraph_type import LinearSubgraph, Subgraph

from ..kernels.base import FakeQuantStage
from ..kernels.context import FakeQuantContext, FakeQuantPatch, kernel_family_from_config
from ..kernels.int import IntFakeQuantContext, int_max_bound
from ..kernels.mxfp import MxFakeQuantContext, _mx_format, _reshape_blocks_last_dim

from .base import TLQOp, TLQOpConfig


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


def _align_v_to_normed(v: Any, normed: torch.Tensor, weight: torch.Tensor, config) -> Any:
    """将 ``value`` 对齐到 MX blocked ``normed`` 形状（与 auto-round ``quant_mx`` 一致）。"""
    if not isinstance(v, torch.Tensor):
        return v
    if v.shape == normed.shape:
        return v
    mx_fmt = _mx_format(config)
    blocked, _, _ = _reshape_blocks_last_dim(v.to(device=normed.device, dtype=normed.dtype), mx_fmt.block_size)
    if blocked.shape == normed.shape:
        return blocked
    return v


class RoundTuneOp(TLQOp):
    """对齐 auto-round round tuning：INT 为整型 grid；MXFP 为 ``normed + v``（``quant_mx``）。"""

    PARAM_KEY = "value"

    SUPPORTED_SUBGRAPH_TYPES = ("linear",)

    def __init__(
        self,
        config: RoundTuneOpConfig,
        subgraph: Subgraph,
    ) -> None:
        if not isinstance(subgraph, LinearSubgraph) or not subgraph.linear_name:
            raise UnsupportedError(
                "RoundTuneOp requires LinearSubgraph with linear_name"
            )
        super().__init__(config, subgraph)
        if len(self.target_modules) != 1:
            raise UnsupportedError("RoundTuneOp requires a single linear target")
        self.layer_path = subgraph.linear_name
        self.op_id = f"{self.layer_path}.{config.type}"
        w_kernel = self.target_modules[self.layer_path].w_kernel
        self._kernel_family = kernel_family_from_config(w_kernel.config)
        if self._kernel_family not in ("int", "mxfp"):
            raise UnsupportedError(
                f"RoundTuneOp does not support dtype {w_kernel.config.dtype!r}"
            )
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
        wrapper.w_kernel.add_listeners(
            FakeQuantStage.PRE_ROUND, self._on_pre_round, op_id=self.op_id
        )

    def unbind(self) -> None:
        self.target_modules[self.layer_path].w_kernel.remove_listeners(self.op_id)

    @property
    def train_params(self) -> dict[str, torch.Tensor]:
        return {self.PARAM_KEY: self._value}

    def _on_pre_round(self, ctx: FakeQuantContext) -> Optional[FakeQuantPatch]:
        if ctx.normed is None:
            raise RuntimeError("RoundTuneOp requires ctx.normed")
        if isinstance(ctx, IntFakeQuantContext):
            return self._on_pre_round_int(ctx)
        if isinstance(ctx, MxFakeQuantContext):
            return self._on_pre_round_mx(ctx)
        return None

    def _on_pre_round_int(self, ctx: IntFakeQuantContext) -> Optional[FakeQuantPatch]:
        if ctx.q_param is None:
            raise RuntimeError("RoundTuneOp requires q_param")

        q_dtype = ctx.q_param.scheme.dtype
        max_bound = int_max_bound(ctx, ctx.config)
        v: Any = ctx.train_tensors.get(self.PARAM_KEY, 0)
        v = _clamp_v(v, q_dtype, max_bound)

        normed = ctx.normed
        if isinstance(v, torch.Tensor) or v not in (0, 0.0, None):
            normed = normed + v

        quantized = _round_ste(normed)
        min_bound = -max_bound - 1
        quantized = quantized.clamp(min=min_bound, max=max_bound)
        return FakeQuantPatch(quantized=quantized)

    def _on_pre_round_mx(self, ctx: MxFakeQuantContext) -> Optional[FakeQuantPatch]:
        weight = self.target_modules[self.layer_path].orig_layer.weight
        v: Any = ctx.train_tensors.get(self.PARAM_KEY, 0)
        v = _align_v_to_normed(v, ctx.normed, weight, ctx.config)

        normed = ctx.normed
        if isinstance(v, torch.Tensor) or v not in (0, 0.0, None):
            normed = normed + v

        mx_fmt = _mx_format(ctx.config)
        normed = torch.clamp(normed, min=-mx_fmt.max_norm, max=mx_fmt.max_norm)
        return FakeQuantPatch(normed=normed)


def _get_round_tune_tlq_op_plugin():
    return RoundTuneOpConfig, RoundTuneOp


register_plugin(_get_round_tune_tlq_op_plugin)
