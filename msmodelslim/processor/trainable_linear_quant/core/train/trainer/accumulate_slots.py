#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Gradient-accumulation slot pairing for TLQ block training."""

from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

import torch

from msmodelslim.processor.trainable_linear_quant.pipeline.runtime.data import (
    BlockInput,
    BlockOutput,
)

TrainingAccumulateSlot = Sequence[Tuple[BlockInput, BlockOutput]]


def iter_tlq_accumulate_slots(
    all_datas: List[BlockInput],
    teacher_outputs: List[BlockOutput],
    indices: torch.Tensor,
    *,
    batch_size: int,
    gradient_accumulate_steps: int,
) -> Iterator[TrainingAccumulateSlot]:
    """按梯度累加步划分训练 slot，保证每个 sample 与 teacher 对齐。

    每个 slot 对应一次 ``loss.backward``（trainer 侧对一个 slot 内多 sample 取均值）。
    """
    gas = max(gradient_accumulate_steps, 1)
    idx_list = [int(i) for i in indices.detach().cpu().flatten().tolist()]
    if not idx_list:
        idx_list = [0]

    for step in range(gas):
        start = step * batch_size
        step_indices = idx_list[start : start + batch_size]
        if not step_indices:
            step_indices = idx_list[:1]

        if len(step_indices) == 1:
            j = step_indices[0]
            yield ((all_datas[j], teacher_outputs[j]),)
        else:
            yield tuple(
                (all_datas[j], teacher_outputs[j]) for j in step_indices
            )


__all__ = ["TrainingAccumulateSlot", "iter_tlq_accumulate_slots"]
