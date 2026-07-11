#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""TLQ ``pre_run`` pipeline step."""

from __future__ import annotations

from typing import TYPE_CHECKING

from msmodelslim.processor.trainable_linear_quant.bootstrap.resolve import resolve_layer_qconfigs
from msmodelslim.processor.trainable_linear_quant.pipeline.setup import BlockSetup
from msmodelslim.utils.logging import get_logger

if TYPE_CHECKING:
    from msmodelslim.processor.trainable_linear_quant.processor import TrainableLinearQuantProcessor


def prepare_tlq_run(processor: "TrainableLinearQuantProcessor") -> None:
    for _, param in processor.model.named_parameters():
        param.requires_grad_(False)

    processor._global_adapter_configs = _load_global_adapter_configs(processor)
    get_logger().info("Resolving TLQ quantization strategies for full model")
    resolve_result = resolve_layer_qconfigs(processor.model, processor.config.strategies)
    processor.layer_qconfigs = resolve_result.layer_qconfigs
    processor._block_setup = BlockSetup(
        model=processor.model,
        operation_configs=processor._train_operation_configs,
        layer_qconfigs=processor.layer_qconfigs,
        train_with_act_quant=processor.config.train_with_act_quant,
        global_adapter_configs=processor._global_adapter_configs,
        adapter=processor.adapter,
        strict_op_install=processor.config.strict_op_install,
    )
    get_logger().debug(
        "Loaded %d global adapter subgraph configs",
        len(processor._global_adapter_configs),
    )


def _load_global_adapter_configs(processor: "TrainableLinearQuantProcessor") -> list:
    adapter = processor.adapter
    if adapter is None or not hasattr(adapter, "get_adapter_config_for_subgraph"):
        return []
    raw = adapter.get_adapter_config_for_subgraph()
    return raw if isinstance(raw, list) else []


__all__ = ["prepare_tlq_run"]
