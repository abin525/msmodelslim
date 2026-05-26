#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""伪量化流水线基类上下文、选项与 listener 补丁（INT/MX 子类见 ``int`` / ``mxfp``）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Literal, Optional, TYPE_CHECKING, Union

import torch

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.ir.qal import QDType, QParam, QStorage

QuantSide = Literal["act", "weight"]
KernelFamily = Literal["int", "mxfp"]

_INT_QDTYPES = frozenset({QDType.INT4, QDType.INT8})
_MXFP_QDTYPES = frozenset({QDType.MXFP4, QDType.MXFP8})


def kernel_family_from_config(config: QConfig) -> KernelFamily:
    """由 ``QConfig.dtype`` 推导 TLQ 行为族（与 kernel 注册表 dispatch 一致）。"""
    q_dtype = QDType(config.dtype)
    if q_dtype in _INT_QDTYPES:
        return "int"
    if q_dtype in _MXFP_QDTYPES:
        return "mxfp"
    raise TypeError(f"unsupported TLQ kernel dtype {q_dtype!r}")


if TYPE_CHECKING:
    from .int import IntFakeQuantContext, IntFakeQuantPatch
    from .mxfp import MxFakeQuantContext, MxFakeQuantPatch

FakeQuantContext = Union["IntFakeQuantContext", "MxFakeQuantContext", "FakeQuantPipelineContextBase"]
FakeQuantListener = Callable[[FakeQuantContext], Optional["FakeQuantPatch"]]
ContextFactory = Callable[
    [QConfig, QuantSide, QStorage, "FakeQuantOptions"],
    FakeQuantContext,
]


@dataclass
class FakeQuantPipelineContextBase:
    """各 dtype 流水线共享的可变状态。"""

    config: QConfig
    side: QuantSide
    float_storage: QStorage
    train_tensors: Dict[str, torch.Tensor]
    normed: Optional[torch.Tensor] = None
    q_param: Optional[QParam] = None
    q_storage: Optional[QStorage] = None

    @property
    def working_tensor(self) -> torch.Tensor:
        return self.float_storage.value

    @property
    def run_ext(self) -> Dict[str, Any]:
        ext = self.float_storage.ext
        return ext if isinstance(ext, dict) else {}


# 跨格式 Op（Smooth）与 listener 签名使用基类即可
FakeQuantPipelineContext = FakeQuantPipelineContextBase


@dataclass
class FakeQuantOptions:
    """单次 ``fake_quantize`` 调用的运行期选项（各格式共用）。"""

    min_val: Optional[torch.Tensor] = None
    max_val: Optional[torch.Tensor] = None
    train_tensors: Dict[str, torch.Tensor] = field(default_factory=dict)
    return_integer: bool = False
    run_ext: Dict[str, Any] = field(default_factory=dict)


def make_float_storage(
    tensor: torch.Tensor,
    *,
    run_ext: Optional[Dict[str, Any]] = None,
) -> QStorage:
    return QStorage(dtype=QDType.FLOAT, value=tensor, ext=dict(run_ext or {}))


@dataclass
class FakeQuantPatch:
    """Listener 对流水线上下的可选改写；格式私有字段经 ``int_patch`` / ``mx_patch`` 分发。"""

    float_tensor: Optional[torch.Tensor] = None
    normed: Optional[torch.Tensor] = None
    quantized: Optional[torch.Tensor] = None
    int_patch: Optional["IntFakeQuantPatch"] = None
    mx_patch: Optional["MxFakeQuantPatch"] = None

    def apply(self, ctx: FakeQuantContext) -> None:
        if self.float_tensor is not None:
            ctx.float_storage = ctx.float_storage.same_like(self.float_tensor)
        if self.normed is not None:
            ctx.normed = self.normed
        if self.int_patch is not None:
            from .int import IntFakeQuantContext

            if not isinstance(ctx, IntFakeQuantContext):
                raise TypeError(
                    f"IntFakeQuantPatch requires IntFakeQuantContext, got {type(ctx).__name__}"
                )
            self.int_patch.apply(ctx)
        if self.mx_patch is not None:
            from .mxfp import MxFakeQuantContext

            if not isinstance(ctx, MxFakeQuantContext):
                raise TypeError(
                    f"MxFakeQuantPatch requires MxFakeQuantContext, got {type(ctx).__name__}"
                )
            self.mx_patch.apply(ctx)
        if self.quantized is not None:
            from .int import IntFakeQuantContext

            if not isinstance(ctx, IntFakeQuantContext):
                raise TypeError("FakeQuantPatch.quantized is only valid for IntFakeQuantContext")
            if ctx.q_param is None:
                raise RuntimeError("FakeQuantPatch.quantized requires q_param")
            ctx.q_storage = QStorage(
                dtype=ctx.q_param.scheme.dtype,
                value=self.quantized,
            )


@dataclass
class FakeQuantResult:
    """``TLQKernel.fake_quantize`` 返回值。"""

    float_out: QStorage
    q_param: QParam
    q_storage: Optional[QStorage] = None

    @property
    def tensor(self) -> torch.Tensor:
        return self.float_out.value

    @property
    def scale(self) -> torch.Tensor:
        return self.q_param.ext["scale"]

    @property
    def offset(self) -> torch.Tensor:
        return self.q_param.ext.get("offset", torch.zeros_like(self.scale))
