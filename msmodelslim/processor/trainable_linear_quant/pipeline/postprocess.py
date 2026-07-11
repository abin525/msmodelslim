#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""TLQ ``process`` and ``postprocess`` pipeline steps."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.trainable_linear_quant.pipeline.finalize import finalize_block
from msmodelslim.processor.trainable_linear_quant.pipeline.runtime import BlockForwardCapture, ForwardCapturePolicy
from msmodelslim.processor.trainable_linear_quant.pipeline.train_block import build_training_context
from msmodelslim.utils.logging import get_logger

if TYPE_CHECKING:
    from msmodelslim.processor.trainable_linear_quant.processor import TrainableLinearQuantProcessor


def run_block_training(processor: "TrainableLinearQuantProcessor", request: BatchProcessRequest) -> None:
    BlockForwardCapture._log_npu_mem("BEFORE_TRAINING")
    ctx = processor._get_session(request.name)
    training = build_training_context(ctx, processor.train_config, processor._handler)

    all_datas = request.datas
    get_logger().info(
        "block %s: starting TLQ training (%d iters, %d samples)",
        request.name,
        processor.train_config.iters,
        len(all_datas),
    )

    if processor._propagation_outputs is not None:
        get_logger().debug(
            "block %s: injecting quantized input from previous layer",
            request.name,
        )
        processor._handler.propagate_outputs_to_inputs(
            request.datas,
            processor._propagation_outputs,
        )

    ctx.train_result = training.trainer.train_block(
        block=request.module,
        all_datas=all_datas,
        float_output=ctx.teacher_outputs,
        device=processor.device,
        optimizer_param_groups=training.optimizer_param_groups,
        tlq_ops=training.tlq_ops,
        block_name=request.name,
    )


def postprocess_block(processor: "TrainableLinearQuantProcessor", request: BatchProcessRequest) -> None:
    ctx = processor._get_session(request.name)

    if processor._propagation_outputs is not None:
        get_logger().debug(
            "block %s: replacing input with quantized output from previous layer",
            request.name,
        )
        processor._handler.propagate_outputs_to_inputs(request.datas, processor._propagation_outputs)

    if processor.config.enable_quanted_input:
        get_logger().debug(
            "block %s: running forward pass with quantized input",
            request.name,
        )
        processor._propagation_outputs = processor._forward_capture.capture_to_request(
            request,
            policy=ForwardCapturePolicy.quanted_input_default(),
        )
        get_logger().debug(
            "block %s: generated %d quantized outputs for next layer",
            request.name,
            len(processor._propagation_outputs),
        )

    get_logger().debug(
        "block %s: applying best parameters and unwrapping",
        request.name,
    )
    with torch.no_grad(), torch.device(device=processor.device):
        finalize_block(
            request.name,
            request.module,
            ctx,
            model=processor.model,
            device=processor.device,
        )

    request.outputs = processor._handler.restore_request_outputs(ctx.pipeline_outputs)


__all__ = ["postprocess_block", "run_block_training"]
