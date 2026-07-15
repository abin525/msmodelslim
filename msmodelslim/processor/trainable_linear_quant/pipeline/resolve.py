#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Session-scoped strategy resolution (``pre_run``): strategies → per-layer qconfigs."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn

from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.processor.trainable_linear_quant.config.processor_config import QuantStrategyConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger

SUPPORTED_LAYER_TYPES = (torch.nn.Linear,)


def _strategy_match(
    layer_name: str,
    include_set: ConfigSet,
    exclude_set: ConfigSet,
) -> bool:
    return layer_name in include_set and layer_name not in exclude_set


def _warn_strategy_conflict(layer_name: str, qconfigs: Dict[str, LinearQConfig]) -> None:
    get_logger().warning(
        "Layer '%s' configuration already exists, skipping to preserve original configuration: %s",
        layer_name,
        qconfigs[layer_name],
    )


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


def resolve_layer_qconfigs(
    model: nn.Module,
    strategies: List[QuantStrategyConfig],
) -> Tuple[Dict[str, LinearQConfig], int]:
    """Map ``strategies`` to per-layer qconfigs; returns ``(layer_qconfigs, supported_layer_count)``."""
    qconfigs: Dict[str, LinearQConfig] = {}
    supported_layers = _supported_layer_names(model)
    get_logger().debug(
        "Resolving %d strategies against %d supported layers",
        len(strategies),
        len(supported_layers),
    )
    get_logger().debug("Supported layers: %s", supported_layers)

    for i, strategy_config in enumerate(strategies):
        get_logger().debug(
            "Processing strategy %d: include=%s, exclude=%s",
            i,
            strategy_config.include,
            strategy_config.exclude,
        )
        include_set = ConfigSet(strategy_config.include)
        exclude_set = ConfigSet(strategy_config.exclude)

        for layer_name in supported_layers:
            if not _strategy_match(layer_name, include_set, exclude_set):
                continue
            if layer_name in qconfigs:
                _warn_strategy_conflict(layer_name, qconfigs)
                continue
            qconfigs[layer_name] = strategy_config.qconfig
            get_logger().debug("Applied strategy %d to layer '%s'", i, layer_name)

        _warning_unmatched_pattern(f"strategies[{i}].include", include_set)
        _warning_unmatched_pattern(f"strategies[{i}].exclude", exclude_set)

    if not qconfigs:
        raise SchemaValidateError(
            "No supported linear layer matched any quantization strategy; "
            "at least one layer must receive a trainable qconfig",
            action=(
                "Please check strategies include/exclude patterns against the model's linear layers"
            ),
        )

    return qconfigs, len(supported_layers)


__all__ = [
    "SUPPORTED_LAYER_TYPES",
    "resolve_layer_qconfigs",
]
