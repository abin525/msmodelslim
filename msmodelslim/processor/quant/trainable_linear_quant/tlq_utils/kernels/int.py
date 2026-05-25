#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""INT4/INT8 对称仿射伪量化 Kernel。"""

from __future__ import annotations

from typing import Generator

import torch

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.ir.qal import QDType, QParam, QScope, QScheme, QStorage

from .base import TLQKernel, FakeQuantStage
from .context import FakeQuantOptions, FakeQuantPipelineContext, FakeQuantResult
from .registry import register_tlq_kernel

_SCALE_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}

_SYMMETRIC_MAX_BOUND: dict[QDType, int] = {
    QDType.INT4: 2 ** (4 - 1) - 1,
    QDType.INT8: 2 ** (8 - 1) - 1,
}


def _broadcast_scale_offset(
    x: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """将 scale/offset 广播到可与 ``x`` 逐元素运算的形状。"""
    if scale.numel() == 1:
        return scale, offset
    if scale.ndim == x.ndim - 1 and scale.shape == x.shape[: scale.ndim]:
        return scale.unsqueeze(-1), offset.unsqueeze(-1)
    if scale.ndim == 1 and x.ndim >= 2 and scale.shape[0] == x.shape[0]:
        view = (-1,) + (1,) * (x.ndim - 1)
        return scale.view(view), offset.view(view)
    view = (-1,) + (1,) * (x.dim() - 1)
    return scale.reshape(view), offset.reshape(view)


def _symmetric_dequantize(q: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    s, o = _broadcast_scale_offset(q, scale, offset)
    return (q - o) * s


@register_tlq_kernel(
    (QDType.INT4, QDType.INT4, QScope.PER_TOKEN, True),
    (QDType.INT4, QDType.INT4, QScope.PER_CHANNEL, True),
    (QDType.INT4, QDType.INT4, QScope.PER_TENSOR, True),
    (QDType.INT8, QDType.INT8, QScope.PER_CHANNEL, True),
    (QDType.INT8, QDType.INT8, QScope.PER_TOKEN, True),
    (QDType.INT8, QDType.INT8, QScope.PER_TENSOR, True),
)
class IntKernel(TLQKernel):
    """INT4/INT8 对称仿射伪量化。"""

    def __init__(self, config: QConfig, side: str) -> None:
        super().__init__(config, side)  # type: ignore[arg-type]
        ext = config.ext
        self.q_scale_thresh = float(ext.get("q_scale_thresh", 1e-5))
        scale_dtype_name = str(ext.get("scale_dtype", "bfloat16"))
        if scale_dtype_name not in _SCALE_DTYPES:
            raise ValueError(
                f"Unsupported scale dtype {scale_dtype_name!r}, expected one of {list(_SCALE_DTYPES)}"
            )
        self.scale_dtype = _SCALE_DTYPES[scale_dtype_name]

    def max_bound(self, ctx: FakeQuantPipelineContext) -> int:
        """量化整数上界；``RoundOp`` 等 Train Op 通过 kernel 实例调用。"""
        override = ctx.run_ext.get("max_bound")
        if override is not None:
            return int(override)
        q_dtype = QDType(self.config.dtype)
        if q_dtype not in _SYMMETRIC_MAX_BOUND:
            raise TypeError(f"q_dtype {q_dtype} is not supported by IntKernel")
        return _SYMMETRIC_MAX_BOUND[q_dtype]

    @staticmethod
    def _compute_abs_range(ctx: FakeQuantPipelineContext) -> None:
        if ctx.min_val is None or ctx.max_val is None:
            t = ctx.working_tensor
            ctx.min_val = torch.clamp(t.min(-1)[0], max=0)
            ctx.max_val = torch.clamp(t.max(-1)[0], min=0)
        else:
            ctx.min_val = torch.min(ctx.min_val, torch.zeros_like(ctx.min_val))
            ctx.max_val = torch.max(ctx.max_val, torch.zeros_like(ctx.max_val))
        ctx.min_abs = -(ctx.min_val)
        ctx.max_abs = ctx.max_val

    def _compute_qparam(self, ctx: FakeQuantPipelineContext) -> None:
        if ctx.min_abs is None or ctx.max_abs is None:
            raise RuntimeError("compute_qparam requires min_abs/max_abs")
        max_bound = self.max_bound(ctx)
        eps = torch.tensor([torch.finfo(torch.float32).eps]).type_as(ctx.min_abs)
        max_v = torch.max(ctx.min_abs, ctx.max_abs)
        scale = torch.max(max_v / float(max_bound), eps)
        scale = torch.where(
            scale < 0,
            torch.clamp(scale, max=-self.q_scale_thresh),
            torch.clamp(scale, min=self.q_scale_thresh),
        )
        scale = scale.to(self.scale_dtype)
        offset = torch.zeros_like(scale)
        ctx.q_param = QParam(
            scheme=QScheme(
                dtype=QDType(ctx.config.dtype),
                scope=QScope(ctx.config.scope),
                symmetric=ctx.config.symmetric,
            ),
            ext={"scale": scale, "offset": offset},
        )

    @staticmethod
    def _affine_normalize(ctx: FakeQuantPipelineContext) -> None:
        if ctx.q_param is None:
            raise RuntimeError("affine_normalize requires q_param")
        x = ctx.working_tensor
        scale = ctx.q_param.ext["scale"]
        offset = ctx.q_param.ext.get("offset", torch.zeros_like(scale))
        s, o = _broadcast_scale_offset(x, scale, offset)
        ctx.normed = x / s + o

    @staticmethod
    def _round_to_integer(ctx: FakeQuantPipelineContext, max_bound: int) -> None:
        if ctx.q_storage is not None:
            return
        if ctx.normed is None:
            raise RuntimeError("round_to_integer requires normed")
        if ctx.q_param is None:
            raise RuntimeError("round_to_integer requires q_param")
        min_bound = -max_bound - 1
        quantized = ctx.normed.round().clamp(min=min_bound, max=max_bound)
        ctx.q_storage = QStorage(dtype=ctx.q_param.scheme.dtype, value=quantized)

    @staticmethod
    def _finalize_output(ctx: FakeQuantPipelineContext, *, return_integer: bool) -> torch.Tensor:
        """训练期 dequantize 得浮点假量化值；unwrap 期 ``return_integer=True`` 取整型权重。"""
        if ctx.q_param is None:
            raise RuntimeError("fake quantize finalize requires q_param")
        if ctx.q_storage is None:
            raise RuntimeError("finalize requires q_storage")
        if return_integer:
            return ctx.q_storage.value
        scale = ctx.q_param.ext["scale"]
        offset = ctx.q_param.ext.get("offset", torch.zeros_like(scale))
        return _symmetric_dequantize(ctx.q_storage.value, scale, offset)

    def _fake_quant_driver(
        self,
        ctx: FakeQuantPipelineContext,
        opts: FakeQuantOptions,
    ) -> Generator[FakeQuantStage, None, FakeQuantResult]:
        yield FakeQuantStage.QUANT_INPUT

        self._compute_abs_range(ctx)
        yield FakeQuantStage.BEFORE_QPARAM

        self._compute_qparam(ctx)
        yield FakeQuantStage.QPARAM_READY

        self._affine_normalize(ctx)
        yield FakeQuantStage.PRE_ROUND

        self._round_to_integer(ctx, self.max_bound(ctx))
        yield FakeQuantStage.QUANTIZED

        out = self._finalize_output(ctx, return_integer=opts.return_integer)
        float_out = ctx.float_storage.same_like(out).to(QDType.FLOAT)
        yield FakeQuantStage.DEQUANT_OUTPUT
        return FakeQuantResult(
            float_out=float_out,
            q_param=ctx.q_param,
            q_storage=ctx.q_storage,
        )
