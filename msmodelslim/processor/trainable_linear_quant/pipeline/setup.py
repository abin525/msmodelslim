#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Block linear wrapping and TLQ op installation."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Type

import torch
from torch import nn

from msmodelslim.processor.anti_outlier.common.subgraph_type import Subgraph
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger

from msmodelslim.processor.trainable_linear_quant.core.ops import (
    TLQOp,
    TLQOpConfig,
    create_linear_tlq_op,
    create_subgraph_tlq_op,
    is_subgraph_op_config,
    load_tlq_op_class,
)
from msmodelslim.processor.trainable_linear_quant.core.subgraph import (
    resolve_subgraphs_for_op,
)
from msmodelslim.processor.trainable_linear_quant.core.wrapper import TrainableLinearQuantWrapper
from msmodelslim.processor.trainable_linear_quant.pipeline.resolve import StrategyResolver


def _subgraph_types_for_op_install(
    op_cls: Type[TLQOp],
    op_config: TLQOpConfig,
) -> Sequence[str]:
    """Subgraph types enabled for a subgraph TLQ op in the current block."""
    enabled = getattr(op_config, "enable_subgraph_type", None)
    if enabled is not None:
        return tuple(enabled)
    return tuple(getattr(op_cls, "SUPPORTED_SUBGRAPH_TYPES", ()))


def _linear_install_key(op_type: str, layer_path: str) -> str:
    return f"{op_type}:linear:{layer_path}"


def _subgraph_install_key(op_type: str, subgraph: Subgraph) -> str:
    return f"{op_type}:{type(subgraph).__name__}"


class OpInstallReporter:
    """Records TLQ op installation outcomes; skipped installs are logged only."""

    def __init__(self) -> None:
        self._skip_reasons: List[Tuple[str, str]] = []
        self._installed = 0

    def record_installed(self) -> None:
        self._installed += 1

    def record_skip(self, key: str, reason: str) -> None:
        self._skip_reasons.append((key, reason))
        get_logger().debug("Skipped TLQ op install for %s: %s", key, reason)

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
        strategy_resolver: Optional[StrategyResolver] = None,
        train_with_act_quant: bool = False,
        global_adapter_configs: Optional[List] = None,
        adapter: Optional[object] = None,
    ) -> None:
        self._model = model
        self._operation_configs = list(operation_configs)
        self._layer_qconfigs = layer_qconfigs
        self._strategy_resolver = strategy_resolver
        self._train_with_act_quant = train_with_act_quant
        self._global_adapter_configs = global_adapter_configs or []
        self._adapter = adapter

    def _qconfig_for_layer(self, layer_name: str) -> Optional[LinearQConfig]:
        cached = self._layer_qconfigs.get(layer_name)
        if cached is not None:
            return cached
        if self._strategy_resolver is None:
            return None
        matched = self._strategy_resolver.match(layer_name)
        if matched is not None:
            self._layer_qconfigs[layer_name] = matched
        return matched

    def wrap_linears(
        self,
        block_name: str,
        block: nn.Module,
    ) -> Dict[str, TrainableLinearQuantWrapper]:
        wrappers_by_path: Dict[str, TrainableLinearQuantWrapper] = {}
        quantized_count = 0

        for layer_name, m in block.named_modules(prefix=block_name):
            if not isinstance(m, nn.Linear):
                continue
            qc = self._qconfig_for_layer(layer_name)
            if qc is None:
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
            "Block wrapping completed: %d layers wrapped",
            quantized_count,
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
        reporter = OpInstallReporter()

        for op_config in self._operation_configs:
            op_cls = load_tlq_op_class(op_config)
            if is_subgraph_op_config(op_config):
                bindings = resolve_subgraphs_for_op(
                    op_cls,
                    op_config,
                    model=self._model,
                    block_name=block_name,
                    wrappers_by_path=wrappers_by_path,
                    global_adapter_configs=self._global_adapter_configs,
                    subgraph_types=_subgraph_types_for_op_install(op_cls, op_config),
                    adapter=self._adapter,
                )
                for subgraph, target_modules in bindings:
                    key = _subgraph_install_key(op_config.type, subgraph)
                    try:
                        op = create_subgraph_tlq_op(
                            op_config,
                            subgraph=subgraph,
                            target_modules=target_modules,
                        )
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
]
