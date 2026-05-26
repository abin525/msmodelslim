#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""INT4/INT8 对称仿射伪量化 driver、Context 子类与 factory。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Generator, Optional

import torch

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.ir.qal import QDType, QParam, QScope, QScheme, QStorage

from .base import FakeQuantDriver, FakeQuantStage, TLQKernel
from .context import (
    FakeQuantOptions,
    FakeQuantPipelineContextBase,
    FakeQuantResult,
    QuantSide,
)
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


@dataclass
class IntFakeQuantContext(FakeQuantPipelineContextBase):
    """INT 对称仿射伪量化流水线状态。"""

    min_val: Optional[torch.Tensor] = None
    max_val: Optional[torch.Tensor] = None
    min_abs: Optional[torch.Tensor] = None
    max_abs: Optional[torch.Tensor] = None


@dataclass
class IntFakeQuantPatch:
    """INT listener 对对称范围的可选改写。"""

    min_abs: Optional[torch.Tensor] = None
    max_abs: Optional[torch.Tensor] = None

    def apply(self, ctx: IntFakeQuantContext) -> None:
        if self.min_abs is not None:
            ctx.min_abs = self.min_abs
        if self.max_abs is not None:
            ctx.max_abs = self.max_abs


def build_int_context(
    config: QConfig,
    side: QuantSide,
    float_storage: QStorage,
    opts: FakeQuantOptions,
) -> IntFakeQuantContext:
    return IntFakeQuantContext(
        config=config,
        side=side,
        float_storage=float_storage,
        train_tensors=dict(opts.train_tensors),
        min_val=opts.min_val,
        max_val=opts.max_val,
    )


def _parse_int_ext(config: QConfig) -> tuple[float, torch.dtype]:
    ext = config.ext
    q_scale_thresh = float(ext.get("q_scale_thresh", 1e-5))
    scale_dtype_name = str(ext.get("scale_dtype", "bfloat16"))
    if scale_dtype_name not in _SCALE_DTYPES:
        raise ValueError(
            f"Unsupported scale dtype {scale_dtype_name!r}, expected one of {list(_SCALE_DTYPES)}"
        )
    return q_scale_thresh, _SCALE_DTYPES[scale_dtype_name]


def _default_max_bound(config: QConfig) -> int:
    q_dtype = QDType(config.dtype)
    if q_dtype not in _SYMMETRIC_MAX_BOUND:
        raise TypeError(f"q_dtype {q_dtype} is not supported by int fake-quant driver")
    return _SYMMETRIC_MAX_BOUND[q_dtype]


def _resolve_max_bound(ctx: IntFakeQuantContext, default_max_bound: int) -> int:
    override = ctx.run_ext.get("max_bound")
    if override is not None:
        return int(override)
    return default_max_bound


def int_max_bound(ctx: IntFakeQuantContext, config: QConfig) -> int:
    return _resolve_max_bound(ctx, _default_max_bound(config))


def _broadcast_scale_offset(
    x: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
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


def _compute_abs_range(ctx: IntFakeQuantContext) -> None:
    if ctx.min_val is None or ctx.max_val is None:
        t = ctx.working_tensor
        ctx.min_val = torch.clamp(t.min(-1)[0], max=0)
        ctx.max_val = torch.clamp(t.max(-1)[0], min=0)
    else:
        ctx.min_val = torch.min(ctx.min_val, torch.zeros_like(ctx.min_val))
        ctx.max_val = torch.max(ctx.max_val, torch.zeros_like(ctx.max_val))
    ctx.min_abs = -(ctx.min_val)
    ctx.max_abs = ctx.max_val


def _compute_qparam(
    ctx: IntFakeQuantContext,
    *,
    config: QConfig,
    max_bound: int,
    q_scale_thresh: float,
    scale_dtype: torch.dtype,
) -> None:
    if ctx.min_abs is None or ctx.max_abs is None:
        raise RuntimeError("compute_qparam requires min_abs/max_abs")
    eps = torch.tensor([torch.finfo(torch.float32).eps]).type_as(ctx.min_abs)
    max_v = torch.max(ctx.min_abs, ctx.max_abs)
    scale = torch.max(max_v / float(max_bound), eps)
    scale = torch.where(
        scale < 0,
        torch.clamp(scale, max=-q_scale_thresh),
        torch.clamp(scale, min=q_scale_thresh),
    )
    scale = scale.to(scale_dtype)
    offset = torch.zeros_like(scale)
    ctx.q_param = QParam(
        scheme=QScheme(
            dtype=QDType(config.dtype),
            scope=QScope(config.scope),
            symmetric=config.symmetric,
        ),
        ext={"scale": scale, "offset": offset},
    )


def _affine_normalize(ctx: IntFakeQuantContext) -> None:
    if ctx.q_param is None:
        raise RuntimeError("affine_normalize requires q_param")
    x = ctx.working_tensor
    scale = ctx.q_param.ext["scale"]
    offset = ctx.q_param.ext.get("offset", torch.zeros_like(scale))
    s, o = _broadcast_scale_offset(x, scale, offset)
    ctx.normed = x / s + o


def _round_to_integer(ctx: IntFakeQuantContext, max_bound: int) -> None:
    if ctx.q_storage is not None:
        return
    if ctx.normed is None:
        raise RuntimeError("round_to_integer requires normed")
    if ctx.q_param is None:
        raise RuntimeError("round_to_integer requires q_param")
    min_bound = -max_bound - 1
    quantized = ctx.normed.round().clamp(min=min_bound, max=max_bound)
    ctx.q_storage = QStorage(dtype=ctx.q_param.scheme.dtype, value=quantized)


def _finalize_output(ctx: IntFakeQuantContext, *, return_integer: bool) -> torch.Tensor:
    if ctx.q_param is None:
        raise RuntimeError("fake quantize finalize requires q_param")
    if ctx.q_storage is None:
        raise RuntimeError("finalize requires q_storage")
    if return_integer:
        return ctx.q_storage.value
    scale = ctx.q_param.ext["scale"]
    offset = ctx.q_param.ext.get("offset", torch.zeros_like(scale))
    return _symmetric_dequantize(ctx.q_storage.value, scale, offset)


def int_fake_quant_driver(
    ctx: IntFakeQuantContext,
    opts: FakeQuantOptions,
    *,
    config: QConfig,
    default_max_bound: int,
    q_scale_thresh: float,
    scale_dtype: torch.dtype,
) -> Generator[FakeQuantStage, None, FakeQuantResult]:
    max_bound = _resolve_max_bound(ctx, default_max_bound)

    yield FakeQuantStage.QUANT_INPUT

    _compute_abs_range(ctx)
    yield FakeQuantStage.BEFORE_QPARAM

    _compute_qparam(
        ctx,
        config=config,
        max_bound=max_bound,
        q_scale_thresh=q_scale_thresh,
        scale_dtype=scale_dtype,
    )
    yield FakeQuantStage.QPARAM_READY

    _affine_normalize(ctx)
    yield FakeQuantStage.PRE_ROUND

    _round_to_integer(ctx, max_bound)
    yield FakeQuantStage.QUANTIZED

    out = _finalize_output(ctx, return_integer=opts.return_integer)
    float_out = ctx.float_storage.same_like(out).to(QDType.FLOAT)
    yield FakeQuantStage.DEQUANT_OUTPUT
    return FakeQuantResult(
        float_out=float_out,
        q_param=ctx.q_param,
        q_storage=ctx.q_storage,
    )


@register_tlq_kernel(
    (QDType.INT4, QDType.INT4, QScope.PER_TOKEN, True),
    (QDType.INT4, QDType.INT4, QScope.PER_CHANNEL, True),
    (QDType.INT4, QDType.INT4, QScope.PER_TENSOR, True),
    (QDType.INT8, QDType.INT8, QScope.PER_CHANNEL, True),
    (QDType.INT8, QDType.INT8, QScope.PER_TOKEN, True),
    (QDType.INT8, QDType.INT8, QScope.PER_TENSOR, True),
)
def create_int_kernel(config: QConfig, side: QuantSide) -> TLQKernel:
    q_scale_thresh, scale_dtype = _parse_int_ext(config)
    default_max_bound = _default_max_bound(config)
    driver: FakeQuantDriver = partial(
        int_fake_quant_driver,
        config=config,
        default_max_bound=default_max_bound,
        q_scale_thresh=q_scale_thresh,
        scale_dtype=scale_dtype,
    )

    return TLQKernel(config, side, driver, build_int_context)
