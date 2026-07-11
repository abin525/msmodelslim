#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Block linear wrapping and TLQ op installation."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

from msmodelslim.core.graph.adapter_filter import filter_adapter_configs_for_processor
from msmodelslim.core.graph.subgraph_type import Subgraph
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger

from msmodelslim.processor.trainable_linear_quant.bootstrap.paths import iter_block_linear_layers
from msmodelslim.processor.trainable_linear_quant.core.install.ops import (
    TLQOp,
    TLQOpConfig,
    create_linear_tlq_op,
    create_subgraph_tlq_op,
    is_subgraph_op_config,
    load_tlq_op_class,
)
from msmodelslim.processor.trainable_linear_quant.core.install.subgraph import (
    partition_adapter_subgraphs,
    subgraph_types_for_op_install,
)
from msmodelslim.processor.trainable_linear_quant.core.quant.wrapper import (
    TrainableLinearQuantWrapper,
    linear_qconfig_should_quantize,
)


def _linear_install_key(op_type: str, layer_path: str) -> str:
    return f"{op_type}:linear:{layer_path}"


def _subgraph_install_key(op_type: str, subgraph: Subgraph) -> str:
    return f"{op_type}:{type(subgraph).__name__}"


def adapter_configs_for_block(
    global_adapter_configs: List,
    op_config: TLQOpConfig,
    block_name: str,
) -> List:
    if not hasattr(op_config, "enable_subgraph_type"):
        return []
    return filter_adapter_configs_for_processor(
        global_adapter_configs,
        op_config,
        block_name,
    )


class OpInstallReporter:
    """Records TLQ op installation outcomes; optional strict fail-fast."""

    def __init__(self, *, strict: bool = False) -> None:
        self._strict = strict
        self._skip_reasons: List[Tuple[str, str]] = []
        self._installed = 0

    def record_installed(self) -> None:
        self._installed += 1

    def record_skip(self, key: str, reason: str) -> None:
        self._skip_reasons.append((key, reason))
        get_logger().debug("Skipped TLQ op install for %s: %s", key, reason)
        if self._strict:
            raise UnsupportedError(f"strict op install failed for {key}: {reason}")

    def finish(self, ops: List[TLQOp]) -> List[TLQOp]:
        skipped = len(self._skip_reasons)
        get_logger().info(
            "TLQ op binding completed: %d installed, %d skipped, %d total instances",
            self._installed,
            skipped,
            len(ops),
        )
        for key, reason in self._skip_reasons:
            get_logger().debug("  skipped %s: %s", key, reason)
        return ops


class BlockSetup:
    """Wrap block linears and install configured TLQ ops."""

    def __init__(
        self,
        model: nn.Module,
        operation_configs: List[TLQOpConfig],
        layer_qconfigs: Dict[str, LinearQConfig],
        train_with_act_quant: bool = False,
        global_adapter_configs: Optional[List] = None,
        adapter: Optional[object] = None,
        strict_op_install: bool = False,
    ) -> None:
        self._model = model
        self._operation_configs = list(operation_configs)
        self._layer_qconfigs = layer_qconfigs
        self._train_with_act_quant = train_with_act_quant
        self._global_adapter_configs = global_adapter_configs or []
        self._adapter = adapter
        self._strict_op_install = strict_op_install

    def wrap_linears(
        self,
        block_name: str,
        block: nn.Module,
    ) -> Dict[str, TrainableLinearQuantWrapper]:
        wrappers_by_path: Dict[str, TrainableLinearQuantWrapper] = {}
        quantized_count = 0
        skipped_count = 0

        for layer_name, m in iter_block_linear_layers(block, block_name):
            qc = self._layer_qconfigs.get(layer_name)
            if qc is None:
                continue
            if not linear_qconfig_should_quantize(qc):
                skipped_count += 1
                get_logger().debug(
                    "Layer '%s' skipped quantization (qconfig above threshold)",
                    layer_name,
                )
                continue
            wrapper = TrainableLinearQuantWrapper(
                m,
                linear_qconfig=qc,
                train_with_act_quant=self._train_with_act_quant,
            )
            wrapper.layer_path = layer_name
            self._model.set_submodule(layer_name, wrapper)
            wrappers_by_path[layer_name] = wrapper
            quantized_count += 1
            get_logger().debug("Layer '%s' wrapped for quantization", layer_name)

        get_logger().info(
            "Block wrapping completed: %d quantized, %d unquantized",
            quantized_count,
            skipped_count,
        )
        return wrappers_by_path

    def install_ops(
        self,
        block_name: str,
        block: nn.Module,
        wrappers_by_path: Dict[str, TrainableLinearQuantWrapper],
    ) -> List[TLQOp]:
        _ = block
        ops: List[TLQOp] = []
        reporter = OpInstallReporter(strict=self._strict_op_install)

        for op_config in self._operation_configs:
            op_cls = load_tlq_op_class(op_config)
            if is_subgraph_op_config(op_config):
                adapter_configs = adapter_configs_for_block(
                    self._global_adapter_configs,
                    op_config,
                    block_name,
                )
                op_subgraphs = partition_adapter_subgraphs(
                    subgraph_types_for_op_install(op_cls, op_config),
                    model=self._model,
                    wrappers_by_path=wrappers_by_path,
                    adapter_configs=adapter_configs,
                    adapter=self._adapter,
                )
                for subgraph in op_subgraphs:
                    key = _subgraph_install_key(op_config.type, subgraph)
                    try:
                        op = create_subgraph_tlq_op(op_config, subgraph=subgraph)
                        op.bind()
                        ops.append(op)
                        reporter.record_installed()
                    except UnsupportedError as exc:
                        reporter.record_skip(key, str(exc))
            else:
                for layer_path, wrapper in sorted(wrappers_by_path.items()):
                    key = _linear_install_key(op_config.type, layer_path)
                    try:
                        op = create_linear_tlq_op(
                            op_config,
                            layer_path=layer_path,
                            wrapper=wrapper,
                        )
                        op.bind()
                        ops.append(op)
                        reporter.record_installed()
                    except UnsupportedError as exc:
                        reporter.record_skip(key, str(exc))

        return reporter.finish(ops)


__all__ = [
    "BlockSetup",
    "OpInstallReporter",
    "adapter_configs_for_block",
]
