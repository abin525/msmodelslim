#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""MXFP4/MXFP8 per-block 伪量化 driver、Context 子类与 factory。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Generator, NamedTuple, Optional

import torch
import torch.nn.functional as F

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


class _MxFormat(NamedTuple):
    ebits: int
    mbits: int
    emax: int
    max_norm: float
    block_size: int
    scale_bits: int


@dataclass
class MxFakeQuantContext(FakeQuantPipelineContextBase):
    """MXFP per-block 伪量化流水线状态。"""

    block_max: Optional[torch.Tensor] = None
    orig_shape: tuple[int, ...] = ()
    pad_len: int = 0


@dataclass
class MxFakeQuantPatch:
    """MXFP listener 对 block max 的可选改写（``max_scale`` 在 driver 中从 train_tensors 读取）。"""

    block_max: Optional[torch.Tensor] = None

    def apply(self, ctx: MxFakeQuantContext) -> None:
        if self.block_max is not None:
            ctx.block_max = self.block_max


def build_mx_context(
    config: QConfig,
    side: QuantSide,
    float_storage: QStorage,
    opts: FakeQuantOptions,
) -> MxFakeQuantContext:
    return MxFakeQuantContext(
        config=config,
        side=side,
        float_storage=float_storage,
        train_tensors=dict(opts.train_tensors),
    )


def mx_block_size(config: QConfig) -> int:
    q_dtype = QDType(config.dtype)
    return int(q_dtype.mx_finfo.block_size)


def _mx_format(config: QConfig) -> _MxFormat:
    q_dtype = QDType(config.dtype)
    if q_dtype not in (QDType.MXFP4, QDType.MXFP8):
        raise TypeError(f"mxfp driver does not support q_dtype {q_dtype}")
    finfo = q_dtype.mx_finfo
    return _MxFormat(
        ebits=finfo.ebits,
        mbits=finfo.mbits,
        emax=finfo.emax,
        max_norm=float(finfo.max_norm),
        block_size=int(finfo.block_size),
        scale_bits=int(finfo.scale_bits),
    )


def _parse_mx_ext(config: QConfig) -> tuple[float, str]:
    ext = config.ext
    init_scale = float(ext.get("init_scale", 1.0))
    mantissa_rounding = str(ext.get("mantissa_rounding", "even"))
    return init_scale, mantissa_rounding


def _floor_ste(x: torch.Tensor) -> torch.Tensor:
    return (x.floor() - x).detach() + x


def _round_ste(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def _reshape_blocks_last_dim(
    tensor: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, tuple[int, ...], int]:
    orig_shape = tuple(tensor.shape)
    work = tensor
    if work.ndim == 1:
        work = work.unsqueeze(0)
    *batch, n = work.shape
    pad_len = (block_size - n % block_size) % block_size
    if pad_len:
        work = F.pad(work, (0, pad_len))
    n = work.shape[-1]
    blocked = work.reshape(*batch, n // block_size, block_size)
    return blocked, orig_shape, pad_len


def _revert_blocks(blocked: torch.Tensor, orig_shape: tuple[int, ...], pad_len: int) -> torch.Tensor:
    *batch, _n_blocks, block_size = blocked.shape
    flat = blocked.reshape(*batch, -1)
    if pad_len:
        flat = flat[..., :-pad_len]
    if len(orig_shape) == 1:
        return flat.reshape(orig_shape)
    return flat.reshape(orig_shape)


def _block_max_abs(tensor: torch.Tensor, block_size: int) -> tuple[torch.Tensor, tuple[int, ...], int]:
    blocked, orig_shape, pad_len = _reshape_blocks_last_dim(tensor, block_size)
    max_val, _ = torch.max(torch.abs(blocked), dim=-1, keepdim=True)
    return max_val, orig_shape, pad_len


def _quantize_mx_element(
    tensor: torch.Tensor,
    *,
    ebits: int,
    mbits: int,
    max_norm: float,
    mantissa_rounding: str,
) -> torch.Tensor:
    if ebits != 0:
        private_exp = _floor_ste(torch.log2(torch.abs(tensor) + (tensor == 0).type(tensor.dtype)))
        min_exp = -(2 ** (ebits - 1)) + 2
        private_exp = private_exp.clip(min=min_exp)
    else:
        private_exp = None

    if private_exp is None:
        tensor = tensor * (2.0 ** float(mbits - 2))
    else:
        tensor = tensor / (2.0 ** private_exp.float()) * (2.0 ** float(mbits - 2))

    if mantissa_rounding == "even":
        abs_tensor = torch.abs(tensor)
        mask_tensor = ((abs_tensor - 0.5) % 2 == torch.zeros_like(abs_tensor)).type(tensor.dtype)
        tensor = torch.sign(tensor) * (_floor_ste(abs_tensor + 0.5) - mask_tensor)
    elif mantissa_rounding == "nearest":
        tensor = torch.sign(tensor) * _round_ste(torch.abs(tensor))
    elif mantissa_rounding == "floor":
        tensor = torch.sign(tensor) * _floor_ste(torch.abs(tensor))
    else:
        raise ValueError(f"mantissa_rounding only supports even, nearest, floor; got {mantissa_rounding!r}")

    if private_exp is None:
        tensor = tensor / (2.0 ** float(mbits - 2))
    else:
        tensor = tensor / (2.0 ** float(mbits - 2)) * (2.0 ** private_exp.float())

    return torch.clamp(tensor, min=-max_norm, max=max_norm)


def _train_scale_tensor(ctx: MxFakeQuantContext, key: str, default: float = 1.0) -> torch.Tensor | float:
    value = ctx.train_tensors.get(key, default)
    if isinstance(value, torch.Tensor):
        return value
    return float(value)


def _compute_block_max(ctx: MxFakeQuantContext, block_size: int) -> None:
    max_val, orig_shape, pad_len = _block_max_abs(ctx.working_tensor, block_size)
    ctx.block_max = max_val
    ctx.orig_shape = orig_shape
    ctx.pad_len = pad_len


def _compute_shared_exp(
    ctx: MxFakeQuantContext,
    *,
    config: QConfig,
    mx_fmt: _MxFormat,
    init_scale: float,
) -> None:
    if ctx.block_max is None:
        raise RuntimeError("compute_shared_exp requires block_max")
    # ``max_scale`` 由 MinmaxTuneOp 在 BEFORE_QPARAM 写入 block_max；此处仅应用 init_scale。
    max_val = ctx.block_max
    init_scale_t = _train_scale_tensor(ctx, "init_scale", init_scale)
    max_val = max_val * float(init_scale_t)

    shared_exp = torch.where(max_val == 0, torch.ones_like(max_val), torch.log2(max_val))
    shared_exp = _floor_ste(shared_exp)
    scale_emax = 2.0 ** float(mx_fmt.scale_bits - 1) - 1
    shared_exp = (shared_exp - float(mx_fmt.emax)).clamp(min=-scale_emax, max=scale_emax)

    ctx.q_param = QParam(
        scheme=QScheme(
            dtype=QDType(config.dtype),
            scope=QScope(config.scope),
            symmetric=config.symmetric,
        ),
        ext={
            "scale": shared_exp,
            "offset": torch.zeros_like(shared_exp),
        },
    )


def _blocked_working_tensor(ctx: MxFakeQuantContext, block_size: int) -> torch.Tensor:
    blocked, _, _ = _reshape_blocks_last_dim(ctx.working_tensor, block_size)
    return blocked


def _affine_normalize_mx(ctx: MxFakeQuantContext, *, block_size: int, mx_fmt: _MxFormat) -> None:
    """``/ scale`` 与 ``max_norm`` clamp；可训练 ``v`` 由 ``RoundTuneOp`` 在 ``PRE_ROUND`` 注入。"""
    if ctx.q_param is None:
        raise RuntimeError("affine_normalize_mx requires q_param")
    shared_exp = ctx.q_param.ext["scale"]
    scale = torch.pow(2.0, shared_exp.float())
    blocked = _blocked_working_tensor(ctx, block_size)
    normed = blocked / scale
    ctx.normed = torch.clamp(normed, min=-mx_fmt.max_norm, max=mx_fmt.max_norm)


def _quantize_mx_storage(
    ctx: MxFakeQuantContext,
    *,
    mx_fmt: _MxFormat,
    mantissa_rounding: str,
) -> None:
    if ctx.q_storage is not None:
        return
    if ctx.normed is None:
        raise RuntimeError("quantize_mx_storage requires normed")
    if ctx.q_param is None:
        raise RuntimeError("quantize_mx_storage requires q_param")
    quantized = _quantize_mx_element(
        ctx.normed,
        ebits=mx_fmt.ebits,
        mbits=mx_fmt.mbits,
        max_norm=mx_fmt.max_norm,
        mantissa_rounding=mantissa_rounding,
    )
    ctx.q_storage = QStorage(dtype=ctx.q_param.scheme.dtype, value=quantized)


def _finalize_mx_output(ctx: MxFakeQuantContext, *, return_integer: bool) -> torch.Tensor:
    if ctx.q_param is None or ctx.q_storage is None:
        raise RuntimeError("finalize_mx requires q_param and q_storage")
    shared_exp = ctx.q_param.ext["scale"]
    scale = torch.pow(2.0, shared_exp.float())
    out_blocked = ctx.q_storage.value * scale
    orig_shape = ctx.orig_shape or tuple(ctx.working_tensor.shape)
    out = _revert_blocks(out_blocked, orig_shape, ctx.pad_len)
    _ = return_integer
    return out.to(ctx.working_tensor.dtype)


def mxfp_fake_quant_driver(
    ctx: MxFakeQuantContext,
    opts: FakeQuantOptions,
    *,
    config: QConfig,
    mx_fmt: _MxFormat,
    init_scale: float,
    mantissa_rounding: str,
) -> Generator[FakeQuantStage, None, FakeQuantResult]:
    yield FakeQuantStage.QUANT_INPUT

    _compute_block_max(ctx, mx_fmt.block_size)
    yield FakeQuantStage.BEFORE_QPARAM

    _compute_shared_exp(ctx, config=config, mx_fmt=mx_fmt, init_scale=init_scale)
    yield FakeQuantStage.QPARAM_READY

    _affine_normalize_mx(ctx, block_size=mx_fmt.block_size, mx_fmt=mx_fmt)
    yield FakeQuantStage.PRE_ROUND

    _quantize_mx_storage(ctx, mx_fmt=mx_fmt, mantissa_rounding=mantissa_rounding)
    yield FakeQuantStage.QUANTIZED

    out = _finalize_mx_output(ctx, return_integer=opts.return_integer)
    float_out = ctx.float_storage.same_like(out).to(QDType.FLOAT)
    yield FakeQuantStage.DEQUANT_OUTPUT
    return FakeQuantResult(
        float_out=float_out,
        q_param=ctx.q_param,
        q_storage=ctx.q_storage,
    )


@register_tlq_kernel(
    (QDType.MXFP4, QDType.MXFP4, QScope.PER_BLOCK, True),
    (QDType.MXFP8, QDType.MXFP8, QScope.PER_BLOCK, True),
)
def create_mxfp_kernel(config: QConfig, side: QuantSide) -> TLQKernel:
    mx_fmt = _mx_format(config)
    init_scale, mantissa_rounding = _parse_mx_ext(config)
    driver: FakeQuantDriver = partial(
        mxfp_fake_quant_driver,
        config=config,
        mx_fmt=mx_fmt,
        init_scale=init_scale,
        mantissa_rounding=mantissa_rounding,
    )
    return TLQKernel(config, side, driver, build_mx_context)
