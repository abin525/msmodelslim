#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Resolve quantization strategies into per-layer LinearQConfig maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from torch import nn

from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.processor.trainable_linear_quant.api.strategies import QuantStrategyConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger

from .paths import SUPPORTED_LAYER_TYPES


def _should_apply_strategy(
    layer_name: str,
    include_set: ConfigSet,
    exclude_set: ConfigSet,
    qconfigs: Dict[str, LinearQConfig],
) -> bool:
    included = layer_name in include_set
    excluded = layer_name in exclude_set
    should_apply = included and not excluded

    if should_apply and layer_name in qconfigs:
        original_config = qconfigs[layer_name]
        get_logger().warning(
            "Layer '%s' configuration already exists, skipping to preserve original configuration: %s",
            layer_name,
            original_config,
        )
        return False

    return should_apply


def _warning_unmatched_pattern(label: str, config_set: ConfigSet) -> None:
    unmatched_keys = [key for key in config_set.unmatched_keys() if key != "*"]
    if unmatched_keys:
        get_logger().warning(
            "These %s patterns are not matched any module, please ensure this is as expected: %s",
            label,
            unmatched_keys,
        )


def _supported_layer_names(model: nn.Module) -> List[str]:
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, SUPPORTED_LAYER_TYPES)
    ]


@dataclass(frozen=True)
class StrategyResolveResult:
    """Outcome of resolving TLQ strategies against a full model."""

    layer_qconfigs: Dict[str, LinearQConfig]
    supported_layer_count: int
    configured_layer_count: int
    per_strategy_applied: Tuple[int, ...]


def resolve_layer_qconfigs(
    model: nn.Module,
    strategies: List[QuantStrategyConfig],
) -> StrategyResolveResult:
    """Map ``strategies`` to ``layer_path -> LinearQConfig`` for the full model."""
    qconfigs: Dict[str, LinearQConfig] = {}
    supported_layers = _supported_layer_names(model)

    get_logger().info(
        "Found %d supported layers for quantization",
        len(supported_layers),
    )
    get_logger().debug("Supported layers: %s", supported_layers)

    if not strategies:
        raise SchemaValidateError(
            "strategies field cannot be empty, at least one quantization strategy must be configured",
            action="Please add at least one QuantStrategyConfig to the strategies field",
        )

    get_logger().info("Processing %d quantization strategies", len(strategies))

    per_strategy_applied: List[int] = []
    for i, strategy_config in enumerate(strategies):
        get_logger().debug(
            "Processing strategy %d: include=%s, exclude=%s",
            i,
            strategy_config.include,
            strategy_config.exclude,
        )
        include_set = ConfigSet(strategy_config.include)
        exclude_set = ConfigSet(strategy_config.exclude)

        strategy_applied_count = 0
        for layer_name in supported_layers:
            if not _should_apply_strategy(layer_name, include_set, exclude_set, qconfigs):
                continue
            qconfigs[layer_name] = strategy_config.qconfig
            strategy_applied_count += 1
            get_logger().debug("Applied strategy %d to layer '%s'", i, layer_name)

        per_strategy_applied.append(strategy_applied_count)
        get_logger().info("Strategy %d applied to %d layers", i, strategy_applied_count)
        _warning_unmatched_pattern(f"strategies[{i}].include", include_set)
        _warning_unmatched_pattern(f"strategies[{i}].exclude", exclude_set)

    configured = len(qconfigs)
    total = len(supported_layers)
    if total:
        coverage_pct = 100.0 * configured / total
        get_logger().info(
            "TLQ strategy resolution complete: %d/%d linear layers configured (%.1f%%)",
            configured,
            total,
            coverage_pct,
        )
    else:
        get_logger().info("TLQ strategy resolution complete: 0 linear layers in model")

    if not qconfigs:
        raise SchemaValidateError(
            "No supported linear layer matched any quantization strategy; "
            "at least one layer must receive a trainable qconfig",
            action=(
                "Please check strategies include/exclude patterns against the model's linear layers"
            ),
        )

    return StrategyResolveResult(
        layer_qconfigs=qconfigs,
        supported_layer_count=total,
        configured_layer_count=configured,
        per_strategy_applied=tuple(per_strategy_applied),
    )


__all__ = [
    "StrategyResolveResult",
    "resolve_layer_qconfigs",
]
