#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""伪量化流水线上下文、选项与 listener 补丁类型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Literal, Optional

import torch

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.ir.qal import QDType, QParam, QStorage

QuantSide = Literal["act", "weight"]
FakeQuantListener = Callable[["FakeQuantPipelineContext"], Optional["FakeQuantPatch"]]


@dataclass
class FakeQuantOptions:
    """单次 ``fake_quantize`` 调用的运行期选项。"""

    min_val: Optional[torch.Tensor] = None
    max_val: Optional[torch.Tensor] = None
    train_tensors: Dict[str, torch.Tensor] = field(default_factory=dict)
    return_integer: bool = False
    run_ext: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeQuantPipelineContext:
    """可监听伪量化流水线可变状态（复用 ``QStorage`` / ``QParam``）。"""

    config: QConfig
    side: QuantSide
    float_storage: QStorage
    train_tensors: Dict[str, torch.Tensor]
    min_val: Optional[torch.Tensor] = None
    max_val: Optional[torch.Tensor] = None
    min_abs: Optional[torch.Tensor] = None
    max_abs: Optional[torch.Tensor] = None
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


def make_float_storage(
    tensor: torch.Tensor,
    *,
    run_ext: Optional[Dict[str, Any]] = None,
) -> QStorage:
    return QStorage(dtype=QDType.FLOAT, value=tensor, ext=dict(run_ext or {}))


@dataclass
class FakeQuantPatch:
    """Listener 对 ``FakeQuantPipelineContext`` 的可选改写。"""

    float_tensor: Optional[torch.Tensor] = None
    min_abs: Optional[torch.Tensor] = None
    max_abs: Optional[torch.Tensor] = None
    normed: Optional[torch.Tensor] = None
    quantized: Optional[torch.Tensor] = None

    def apply(self, ctx: FakeQuantPipelineContext) -> None:
        if self.float_tensor is not None:
            ctx.float_storage = ctx.float_storage.same_like(self.float_tensor)
        if self.min_abs is not None:
            ctx.min_abs = self.min_abs
        if self.max_abs is not None:
            ctx.max_abs = self.max_abs
        if self.normed is not None:
            ctx.normed = self.normed
        if self.quantized is not None:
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
        """伪量化后的浮点张量（与 ``float_out.value`` 一致）。"""
        return self.float_out.value

    @property
    def scale(self) -> torch.Tensor:
        return self.q_param.ext["scale"]

    @property
    def offset(self) -> torch.Tensor:
        return self.q_param.ext.get("offset", torch.zeros_like(self.scale))
