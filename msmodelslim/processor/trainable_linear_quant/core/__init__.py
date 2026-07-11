#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Trainable linear quant core engine."""

from msmodelslim.processor.trainable_linear_quant.core.install.ops import (
    MinmaxTuneOp,
    MinmaxTuneOpConfig,
    RoundTuneOp,
    RoundTuneOpConfig,
    TrainableSmoothOp,
    TrainableSmoothOpConfig,
    TLQOp,
    TLQOpConfig,
    create_subgraph_tlq_op,
    registered_tlq_op_types,
)
from msmodelslim.processor.trainable_linear_quant.core.quant.kernels import (
    FakeQuantPipelineContext,
    FakeQuantStage,
    TLQKernel,
    create_tlq_kernel,
    ensure_tlq_kernel_registered,
)
from msmodelslim.processor.trainable_linear_quant.core.quant.wrapper import (
    TrainableLinearQuantWrapper,
    linear_qconfig_should_quantize,
    validate_trainable_linear_qconfig,
)

__all__ = [
    "MinmaxTuneOpConfig",
    "MinmaxTuneOp",
    "RoundTuneOpConfig",
    "RoundTuneOp",
    "TrainableSmoothOpConfig",
    "TLQOpConfig",
    "TrainableSmoothOp",
    "FakeQuantPipelineContext",
    "FakeQuantStage",
    "TLQKernel",
    "TLQOp",
    "TrainableLinearQuantWrapper",
    "create_subgraph_tlq_op",
    "ensure_tlq_kernel_registered",
    "create_tlq_kernel",
    "linear_qconfig_should_quantize",
    "registered_tlq_op_types",
    "validate_trainable_linear_qconfig",
    "BlockLossEvaluator",
    "BlockTrainResult",
    "TrainableLinearQuantBlockTrainer",
]


def __getattr__(name: str):
    if name in {"BlockLossEvaluator", "BlockTrainResult", "TrainableLinearQuantBlockTrainer"}:
        from msmodelslim.processor.trainable_linear_quant.core.train import trainer as _trainer

        return getattr(_trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
