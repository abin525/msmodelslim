#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal, Optional

import torch
from pydantic import Field
from torch import nn

from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.plugin import register_plugin

from msmodelslim.core.graph.subgraph_type import LinearSubgraph, Subgraph

from ..kernels.base import FakeQuantStage
from ..kernels.context import FakeQuantContext, FakeQuantPatch, kernel_family_from_config
from ..kernels.int import IntFakeQuantContext, IntFakeQuantPatch
from ..kernels.mxfp import MxFakeQuantContext, MxFakeQuantPatch

from .base import TLQOp, TLQOpConfig


class MinmaxTuneOpConfig(TLQOpConfig):
    type: Literal["minmax_tune"] = Field(default="minmax_tune", description="插件类型：minmax_tune")
    lr: Optional[float] = Field(default=None, gt=0.0)


class MinmaxTuneOp(TLQOp):
    """对齐 auto-round minmax tuning：INT 调对称范围；MXFP 仅 ``max_scale`` 缩放 block max。"""

    MIN_KEY = "min_scale"
    MAX_KEY = "max_scale"

    SUPPORTED_SUBGRAPH_TYPES = ("linear",)

    def __init__(
        self,
        config: MinmaxTuneOpConfig,
        subgraph: Subgraph,
    ) -> None:
        if not isinstance(subgraph, LinearSubgraph) or not subgraph.linear_name:
            raise UnsupportedError(
                "MinmaxTuneOp requires LinearSubgraph with linear_name"
            )
        super().__init__(config, subgraph)
        if len(self.target_modules) != 1:
            raise UnsupportedError("MinmaxTuneOp requires a single linear target")
        self.layer_path = subgraph.linear_name
        self.op_id = f"{self.layer_path}.{config.type}"
        w_kernel = self.target_modules[self.layer_path].w_kernel
        self._kernel_family = kernel_family_from_config(w_kernel.config)
        if self._kernel_family not in ("int", "mxfp"):
            raise UnsupportedError(
                f"MinmaxTuneOp does not support dtype {w_kernel.config.dtype!r}"
            )
        self.init_params()

    def init_params(self) -> None:
        weight = self.target_modules[self.layer_path].orig_layer.weight
        shape = (1,) if weight.dim() < 2 else (weight.shape[0],)
        dev = weight.device
        self._min_scale: Optional[nn.Parameter] = None
        if self._kernel_family == "int":
            self._min_scale = nn.Parameter(
                torch.ones(shape, dtype=torch.float32, device=dev), requires_grad=True
            )
        self._max_scale = nn.Parameter(
            torch.ones(shape, dtype=torch.float32, device=dev), requires_grad=True
        )

    def bind(self) -> None:
        wrapper = self.target_modules[self.layer_path]
        wrapper.register_train_op(self, side="weight")
        wrapper.w_kernel.add_listeners(
            FakeQuantStage.BEFORE_QPARAM, self._on_before_qparam, op_id=self.op_id
        )

    def unbind(self) -> None:
        self.target_modules[self.layer_path].w_kernel.remove_listeners(self.op_id)

    @property
    def train_params(self) -> dict[str, torch.Tensor]:
        params = {self.MAX_KEY: self._max_scale}
        if self._min_scale is not None:
            params[self.MIN_KEY] = self._min_scale
        return params

    def _on_before_qparam(self, ctx: FakeQuantContext) -> Optional[FakeQuantPatch]:
        if isinstance(ctx, IntFakeQuantContext):
            return self._on_before_qparam_int(ctx)
        if isinstance(ctx, MxFakeQuantContext):
            return self._on_before_qparam_mx(ctx)
        return None

    def _on_before_qparam_int(self, ctx: IntFakeQuantContext) -> Optional[FakeQuantPatch]:
        if ctx.min_val is None or ctx.max_val is None:
            return None
        min_scale = self._clamped_scale(ctx, self.MIN_KEY, default=1.0)
        max_scale = self._clamped_scale(ctx, self.MAX_KEY, default=1.0)
        return FakeQuantPatch(
            int_patch=IntFakeQuantPatch(
                min_abs=-(ctx.min_val * min_scale),
                max_abs=ctx.max_val * max_scale,
            ),
        )

    def _on_before_qparam_mx(self, ctx: MxFakeQuantContext) -> Optional[FakeQuantPatch]:
        if ctx.block_max is None:
            return None
        max_scale = self._clamped_scale(ctx, self.MAX_KEY, default=1.0)
        if isinstance(max_scale, torch.Tensor):
            block_max = ctx.block_max * max_scale.unsqueeze(-1).to(ctx.block_max.device)
        else:
            block_max = ctx.block_max * float(max_scale)
        return FakeQuantPatch(mx_patch=MxFakeQuantPatch(block_max=block_max))

    @staticmethod
    def _clamped_scale(ctx: FakeQuantContext, key: str, *, default: float) -> torch.Tensor | float:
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
