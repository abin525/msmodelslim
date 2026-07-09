#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Resolve quantization strategies into per-layer LinearQConfig maps."""

from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, Field
from torch import nn

from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.logging import get_logger

from .layer_keys import SUPPORTED_LAYER_TYPES


def _warning_unmatched_pattern(label: str, config_set: ConfigSet) -> None:
    unmatched_keys = [key for key in config_set.unmatched_keys() if key != "*"]
    if unmatched_keys:
        get_logger().warning(
            "These %s patterns are not matched any module, please ensure this is as expected: %s",
            label,
            unmatched_keys,
        )


class QuantStrategyConfig(BaseModel):
    qconfig: LinearQConfig = Field(description="量化配置")
    include: List[str] = Field(default_factory=lambda: ["*"], description="包含的模块名称")
    exclude: List[str] = Field(default_factory=list, description="排除的模块名称")


class StrategyResolver:
    """Map ``strategies`` to ``layer_path -> LinearQConfig`` for the full model."""

    def __init__(
        self,
        model: nn.Module,
        strategies: List[QuantStrategyConfig],
    ) -> None:
        self._model = model
        self._strategies = list(strategies)

    def resolve(self) -> Dict[str, LinearQConfig]:
        qconfigs: Dict[str, LinearQConfig] = {}
        supported_layers = self._supported_layer_names()

        get_logger().info(
            "Found %d supported layers for quantization",
            len(supported_layers),
        )
        get_logger().debug("Supported layers: %s", supported_layers)

        if not self._strategies:
            get_logger().warning(
                "No quantization strategies configured; no layer will receive a trainable qconfig"
            )
            return qconfigs

        get_logger().info("Processing %d quantization strategies", len(self._strategies))

        for i, strategy_config in enumerate(self._strategies):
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
                if (
                    layer_name in include_set
                    and layer_name not in exclude_set
                    and layer_name not in qconfigs
                ):
                    qconfigs[layer_name] = strategy_config.qconfig
                    strategy_applied_count += 1
                    get_logger().debug("Applied strategy %d to layer '%s'", i, layer_name)

            get_logger().info("Strategy %d applied to %d layers", i, strategy_applied_count)
            _warning_unmatched_pattern(f"strategies[{i}].include", include_set)
            _warning_unmatched_pattern(f"strategies[{i}].exclude", exclude_set)

        get_logger().info("Layer qconfigs built: %d layers configured", len(qconfigs))
        return qconfigs

    def _supported_layer_names(self) -> List[str]:
        return [
            name
            for name, module in self._model.named_modules()
            if isinstance(module, SUPPORTED_LAYER_TYPES)
        ]


__all__ = ["QuantStrategyConfig", "StrategyResolver"]
