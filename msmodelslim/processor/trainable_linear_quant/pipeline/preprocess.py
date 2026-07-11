#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""TLQ ``preprocess`` pipeline step."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.trainable_linear_quant.pipeline.runtime import (
    BlockForwardCapture,
    BlockTLQContext,
    ForwardCapturePolicy,
)
from msmodelslim.utils.logging import get_logger

if TYPE_CHECKING:
    from msmodelslim.processor.trainable_linear_quant.processor import TrainableLinearQuantProcessor


def preprocess_block(processor: "TrainableLinearQuantProcessor", request: BatchProcessRequest) -> None:
    param_device = next(request.module.parameters()).device
    processor.device = str(param_device)

    ctx = BlockTLQContext(
        block_name=request.name,
        device=torch.device(param_device),
    )
    teacher_outputs = processor._forward_capture.capture_and_cleanup(
        request,
        policy=ForwardCapturePolicy.preprocess_default(),
    )
    ctx.teacher_outputs = teacher_outputs
    ctx.pipeline_outputs = list(teacher_outputs)
    get_logger().info(
        "block %s: captured %d float teacher outputs",
        request.name,
        len(ctx.teacher_outputs),
    )

    with torch.device(device=processor.device):
        if processor._block_setup is None:
            raise RuntimeError("BlockSetup not initialized; run pre_run first")
        processor._block_setup.setup_block(request.name, request.module, ctx)

    processor._sessions[request.name] = ctx
    BlockForwardCapture._log_npu_mem("AFTER_WRAPPING")


__all__ = ["preprocess_block"]
