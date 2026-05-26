#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""可监听检查点的 TLQ Kernel 工具类（listener 框架，dtype 数学由注入的 driver 实现）。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import (
    Callable,
    DefaultDict,
    Generator,
    List,
    Optional,
    Union,
)

import torch

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.ir.qal import QStorage

from .context import (
    ContextFactory,
    FakeQuantContext,
    FakeQuantListener,
    FakeQuantOptions,
    FakeQuantPipelineContext,
    FakeQuantResult,
    QuantSide,
    make_float_storage,
)


class FakeQuantStage(str, Enum):
    """伪量化 forward 路径上的可监听检查点（INT / MXFP 共用枚举，语义见各 driver）。"""

    QUANT_INPUT = "quant_input"
    BEFORE_QPARAM = "before_qparam"
    QPARAM_READY = "qparam_ready"
    PRE_ROUND = "pre_round"
    QUANTIZED = "quantized"
    DEQUANT_OUTPUT = "dequant_output"


FakeQuantDriver = Callable[
    [FakeQuantContext, FakeQuantOptions],
    Generator[FakeQuantStage, None, FakeQuantResult],
]


@dataclass
class _ListenerEntry:
    op_id: str
    fn: FakeQuantListener


class TLQKernel:
    """可监听伪量化工具类：持有无状态 ``driver``，训练 Op 通过 ``add_listeners`` 注入。"""

    def __init__(
        self,
        config: QConfig,
        side: QuantSide,
        driver: FakeQuantDriver,
        context_factory: ContextFactory,
    ) -> None:
        self.config = config
        self.side = side
        self._driver = driver
        self._context_factory = context_factory
        self._listeners: DefaultDict[FakeQuantStage, List[_ListenerEntry]] = defaultdict(list)

    def add_listeners(self, stage: FakeQuantStage, fn: FakeQuantListener, *, op_id: str) -> None:
        self._listeners[stage].append(_ListenerEntry(op_id=op_id, fn=fn))

    def remove_listeners(self, op_id: str) -> None:
        for stage in list(self._listeners):
            self._listeners[stage] = [e for e in self._listeners[stage] if e.op_id != op_id]
            if not self._listeners[stage]:
                del self._listeners[stage]

    def fake_quantize(
        self,
        tensor: Union[torch.Tensor, QStorage],
        opts: Optional[FakeQuantOptions] = None,
    ) -> FakeQuantResult:
        opts = opts or FakeQuantOptions()
        if isinstance(tensor, QStorage):
            float_storage = tensor
        else:
            float_storage = make_float_storage(tensor, run_ext=dict(opts.run_ext))
        ctx = self._context_factory(self.config, self.side, float_storage, opts)
        driver = self._driver(ctx, opts)
        try:
            while True:
                stage = next(driver)
                self._dispatch(stage, ctx)
        except StopIteration as stop:
            result: FakeQuantResult = stop.value
            return result

    def _dispatch(self, stage: FakeQuantStage, ctx: FakeQuantContext) -> None:
        for entry in self._listeners.get(stage, ()):
            patch = entry.fn(ctx)
            if patch is not None:
                patch.apply(ctx)
