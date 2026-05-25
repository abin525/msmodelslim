#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""可训练 Smooth Op（source/target 安装规格 + 可训练 scale）。"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

import torch
from pydantic import Field, field_validator
from torch import nn

from msmodelslim.processor.anti_outlier.common.scale_computation import (
    prepare_mqga_parameters,
    reduce_scales_for_mqga_mean,
)
from msmodelslim.processor.anti_outlier.common.subgraph_fusion import apply_smooth_scale_shift
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.plugin import register_plugin

from ..op_install import TLQOpInstallSpec
from ..kernels.base import FakeQuantStage
from ..kernels.context import FakeQuantPatch, FakeQuantPipelineContext
from .base import TLQOp, TLQOpConfig

SMOOTH_SCALE_KEY = "smooth_scale"
SMOOTH_SCALE_EPS = 1e-5

SMOOTH_SUPPORTED_SUBGRAPH_TYPES = (
    "norm-linear",
    "linear-linear",
    "ov",
    "up-down",
)


class TrainableSmoothOpConfig(TLQOpConfig):
    type: Literal["trainable_smooth"] = Field(
        default="trainable_smooth", description="插件类型：trainable_smooth"
    )
    lr: Optional[float] = Field(default=None, gt=0.0)
    enable_subgraph_type: List[str] = Field(
        default_factory=lambda: list(SMOOTH_SUPPORTED_SUBGRAPH_TYPES),
        description="启用的 Smooth 子图类型，须为 SMOOTH_SUPPORTED_SUBGRAPH_TYPES 子集",
    )
    include: Optional[List[str]] = Field(default=None, description="子图入口 include 通配")
    exclude: Optional[List[str]] = Field(default=None, description="子图入口 exclude 通配")

    @field_validator("enable_subgraph_type")
    @classmethod
    def _validate_subgraph_types(cls, v: List[str]) -> List[str]:
        allowed = set(SMOOTH_SUPPORTED_SUBGRAPH_TYPES)
        unknown = [t for t in v if t not in allowed]
        if unknown:
            raise ValueError(
                f"enable_subgraph_type contains unsupported types {unknown!r}; "
                f"expected subset of {sorted(allowed)}"
            )
        return v


class TrainableSmoothOp(TLQOp):
    """可训练 Smooth：训练期在 adapter targets 上 W/s + X×s；finalize 在 source 上 act 迁移。"""

    PARAM_KEY = SMOOTH_SCALE_KEY
    SUPPORTED_SUBGRAPH_TYPES = SMOOTH_SUPPORTED_SUBGRAPH_TYPES

    def __init__(
        self,
        config: TrainableSmoothOpConfig,
        op_install: TLQOpInstallSpec,
        adapter: Any = None,
        **kwargs: Any,
    ) -> None:
        if op_install.subgraph_type not in SMOOTH_SUPPORTED_SUBGRAPH_TYPES:
            raise UnsupportedError(
                f"TrainableSmoothOp unsupported subgraph_type: {op_install.subgraph_type!r}"
            )
        if op_install.source_module is None:
            raise UnsupportedError("TrainableSmoothOp requires source_module")
        super().__init__(config, op_install, **kwargs)
        self._num_attention_heads: Optional[int] = None
        self._num_key_value_heads: Optional[int] = None
        if self.subgraph_type == "ov":
            self._num_attention_heads, self._num_key_value_heads = self._ov_head_counts(adapter)
        self.init_params()

    @staticmethod
    def _ov_head_counts(adapter: Any) -> tuple[int, int]:
        """OV head 数：``adapter.get_num_*_heads`` 或 ``adapter.config``（对齐 smooth_base）。"""
        if adapter is None:
            raise UnsupportedError("OV smooth requires model adapter")
        get_attn = getattr(adapter, "get_num_attention_heads", None)
        get_kv = getattr(adapter, "get_num_key_value_heads", None)
        if callable(get_attn) and callable(get_kv):
            return int(get_attn()), int(get_kv())
        cfg = getattr(adapter, "config", None)
        if cfg is None:
            raise UnsupportedError(
                "adapter must implement get_num_attention_heads/get_num_key_value_heads or expose config"
            )
        n_attn = None
        for key in ("num_attention_heads", "n_head", "num_heads", "heads_num"):
            n_attn = getattr(cfg, key, None)
            if n_attn is not None:
                break
        if not n_attn:
            raise UnsupportedError("adapter.config must have num_attention_heads, n_head or num_heads")
        n_kv = getattr(cfg, "num_key_value_heads", None) or n_attn
        return int(n_attn), int(n_kv)

    def _listener_smooth_scale(self, scale: torch.Tensor) -> torch.Tensor:
        """1D smooth scale；OV/GQA 时按 head 数展开。"""
        flat = scale.reshape(-1).clamp(min=SMOOTH_SCALE_EPS)
        if (
            self.subgraph_type != "ov"
            or self._num_attention_heads is None
            or self._num_key_value_heads is None
            or self._num_attention_heads == self._num_key_value_heads
        ):
            return flat
        ratio, _ = prepare_mqga_parameters(self._num_attention_heads, self._num_key_value_heads)
        expanded, _ = reduce_scales_for_mqga_mean(flat, ratio, self._num_attention_heads)
        return expanded

    def _smooth_factor(
        self,
        scale: torch.Tensor,
        tensor: torch.Tensor,
        *,
        for_weight: bool,
    ) -> torch.Tensor:
        s = self._listener_smooth_scale(scale).to(dtype=tensor.dtype, device=tensor.device)
        if for_weight:
            return s.unsqueeze(0)
        return s.view(*((1,) * (tensor.dim() - 1)), -1)

    @torch.no_grad()
    def _fuse_source_activation(self, scale: torch.Tensor) -> None:
        """finalize：activation ×s 等价写入 source（norm 或 linear）。"""
        source = self.op_install.source_module
        inv = (1.0 / scale.reshape(-1).clamp(min=SMOOTH_SCALE_EPS)).to(
            dtype=source.weight.dtype, device=source.weight.device
        )
        if getattr(source, "bias", None) is not None:
            source.bias.mul_(inv.squeeze())
        if self.subgraph_type == "norm-linear":
            apply_smooth_scale_shift(source, inv.squeeze(), None, None)
            return
        if self.subgraph_type not in SMOOTH_SUPPORTED_SUBGRAPH_TYPES:
            raise UnsupportedError(f"unsupported smooth subgraph_type: {self.subgraph_type!r}")
        if not isinstance(source, nn.Linear):
            raise UnsupportedError(
                f"linear act fusion expects nn.Linear source, got {type(source).__name__}"
            )
        apply_smooth_scale_shift(
            source,
            inv.view(-1, 1),
            None,
            getattr(source, "name", None),
        )

    def init_params(self) -> None:
        first = next(iter(self.target_modules.values()))
        in_features = first.orig_layer.weight.shape[1]
        dev = first.orig_layer.weight.device
        self._smooth_scale = nn.Parameter(
            torch.ones(in_features, dtype=torch.float32, device=dev),
            requires_grad=True,
        )

    def bind(self) -> None:
        for wrapper in self.target_modules.values():
            wrapper.register_train_op(self, side="both")
            wrapper.w_kernel.listen(
                FakeQuantStage.QUANT_INPUT, self._on_weight_quant_input, op_id=self.op_id
            )
            if wrapper.x_kernel is not None:
                wrapper.x_kernel.listen(
                    FakeQuantStage.QUANT_INPUT, self._on_act_quant_input, op_id=self.op_id
                )

    def unbind(self) -> None:
        for wrapper in self.target_modules.values():
            wrapper.w_kernel.unlisten(self.op_id)
            if wrapper.x_kernel is not None:
                wrapper.x_kernel.unlisten(self.op_id)

    @property
    def train_params(self) -> dict[str, torch.Tensor]:
        return {self.PARAM_KEY: self._smooth_scale}

    @torch.no_grad()
    def post_train_apply(self, block: nn.Module) -> Dict[str, torch.Tensor]:
        """unwrap 之后：activation ×s 写入 adapter source；target weight ÷s 已在 unwrap 完成。"""
        _ = block
        ref = next(iter(self.target_modules.values())).orig_layer
        scale = self.train_params[self.PARAM_KEY].to(
            dtype=ref.weight.dtype, device=ref.weight.device
        )
        self._fuse_source_activation(scale)
        return {}

    def _get_scale_tensor(self, ctx: FakeQuantPipelineContext) -> torch.Tensor:
        scale = ctx.train_tensors[self.PARAM_KEY]
        scale.data.clamp_(min=SMOOTH_SCALE_EPS)
        return scale

    def _on_weight_quant_input(self, ctx: FakeQuantPipelineContext) -> FakeQuantPatch:
        factor = self._smooth_factor(
            self._get_scale_tensor(ctx), ctx.working_tensor, for_weight=True
        )
        return FakeQuantPatch(float_tensor=ctx.working_tensor / factor)

    def _on_act_quant_input(self, ctx: FakeQuantPipelineContext) -> FakeQuantPatch:
        factor = self._smooth_factor(
            self._get_scale_tensor(ctx), ctx.working_tensor, for_weight=False
        )
        return FakeQuantPatch(float_tensor=ctx.working_tensor * factor)


def _get_trainable_smooth_tlq_op_plugin():
    return TrainableSmoothOpConfig, TrainableSmoothOp


register_plugin(_get_trainable_smooth_tlq_op_plugin)
