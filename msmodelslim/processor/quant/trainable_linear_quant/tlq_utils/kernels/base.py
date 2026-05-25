#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""可监听检查点的 TLQ Kernel 基类（仅 listener 框架，不含 dtype 数学）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import DefaultDict, Generator, List, Optional, Union

import torch

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.ir.qal import QStorage

from .context import (
    FakeQuantListener,
    FakeQuantOptions,
    FakeQuantPipelineContext,
    FakeQuantResult,
    QuantSide,
    make_float_storage,
)


class FakeQuantStage(str, Enum):
    """伪量化 forward 路径上的可监听检查点（全 Kernel / Train Op 共享）。"""

    QUANT_INPUT = "quant_input"
    BEFORE_QPARAM = "before_qparam"
    QPARAM_READY = "qparam_ready"
    PRE_ROUND = "pre_round"
    QUANTIZED = "quantized"
    DEQUANT_OUTPUT = "dequant_output"


@dataclass
class _ListenerEntry:
    """单个 stage 上的一条 listener 注册项（按 op_id 可批量移除）。"""

    op_id: str
    fn: FakeQuantListener


class TLQKernel(ABC):
    """可监听伪量化框架：子类实现 ``_fake_quant_driver``，训练 Op 通过 ``listen`` 注入。"""

    def __init__(self, config: QConfig, side: QuantSide) -> None:
        self.config = config
        self.side = side
        self._listeners: DefaultDict[FakeQuantStage, List[_ListenerEntry]] = defaultdict(list)

    def listen(self, stage: FakeQuantStage, fn: FakeQuantListener, *, op_id: str) -> None:
        """在指定检查点注册 listener；``op_id`` 用于 ``unlisten`` 按 Op 解绑。"""
        self._listeners[stage].append(_ListenerEntry(op_id=op_id, fn=fn))

    def unlisten(self, op_id: str) -> None:
        """移除某 Op 在所有 stage 上的 listener。"""
        for stage in list(self._listeners):
            self._listeners[stage] = [e for e in self._listeners[stage] if e.op_id != op_id]
            if not self._listeners[stage]:
                del self._listeners[stage]

    def fake_quantize(
        self,
        tensor: Union[torch.Tensor, QStorage],
        opts: Optional[FakeQuantOptions] = None,
    ) -> FakeQuantResult:
        """执行一次完整伪量化：driver yield stage → dispatch listeners → 继续，直至 return 结果。"""
        opts = opts or FakeQuantOptions()
        if isinstance(tensor, QStorage):
            float_storage = tensor
        else:
            float_storage = make_float_storage(tensor, run_ext=dict(opts.run_ext))
        ctx = FakeQuantPipelineContext(
            config=self.config,
            side=self.side,
            float_storage=float_storage,
            train_tensors=dict(opts.train_tensors),
            min_val=opts.min_val,
            max_val=opts.max_val,
        )
        driver = self._fake_quant_driver(ctx, opts)
        try:
            while True:
                stage = next(driver)
                self._dispatch(stage, ctx)
        except StopIteration as stop:
            result: FakeQuantResult = stop.value
            return result

    def _dispatch(self, stage: FakeQuantStage, ctx: FakeQuantPipelineContext) -> None:
        """运行当前 stage 的全部 listener，将非空 patch 应用到 ctx。

        同一 stage 上多个 Op 按 ``listen`` 注册顺序依次执行；后执行的 Op 能看到前面 patch 后的 ctx。
        """
        for entry in self._listeners.get(stage, ()):
            patch = entry.fn(ctx)
            if patch is not None:
                patch.apply(ctx)

    @abstractmethod
    def _fake_quant_driver(
        self,
        ctx: FakeQuantPipelineContext,
        opts: FakeQuantOptions,
    ) -> Generator[FakeQuantStage, None, FakeQuantResult]:
        """子类实现伪量化步骤序列：每步计算后 ``yield stage``，最后 ``return FakeQuantResult``。

        yield 之后的 listener 通过 patch 改写 ctx，下一步应基于 patch 后的状态继续。
        """
