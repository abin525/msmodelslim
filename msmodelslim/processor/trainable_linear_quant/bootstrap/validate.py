#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Startup validation for trainable linear quant processor configuration."""

from __future__ import annotations

from typing import Any

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.ir.qal import QScope
from msmodelslim.utils.exception import SchemaValidateError

from msmodelslim.processor.trainable_linear_quant.core.install.ops.base import registered_tlq_op_types
from msmodelslim.processor.trainable_linear_quant.core.quant.wrapper import validate_trainable_linear_qconfig

_SUPPORTED_AMP_DTYPES = frozenset({"float16", "bfloat16"})


def _validate_qconfig_group_size(qconfig: QConfig, field_path: str) -> None:
    is_per_group = qconfig.scope == QScope.PER_GROUP
    has_group_size = "group_size" in qconfig.ext

    if is_per_group:
        if not has_group_size:
            raise SchemaValidateError(
                f"When quantization config scope is per_group, "
                f"ext field must contain group_size, "
                f"but {field_path} does not have group_size field",
                action=f"Please add group_size parameter to {field_path} ext field",
            )
        group_size = qconfig.ext["group_size"]
        if not isinstance(group_size, int) or group_size <= 0:
            raise SchemaValidateError(
                f"When quantization config scope is per_group, "
                f"group_size in ext field must be a positive integer, "
                f"but {field_path} has group_size={group_size}",
                action=f"Please set {field_path} ext.group_size to a positive integer",
            )
    elif has_group_size:
        raise SchemaValidateError(
            f"When quantization config scope is not per_group, "
            f"ext field should not contain group_size, but {field_path} has group_size field",
            action=f"Please remove group_size parameter from {field_path} ext field",
        )


def _validate_linear_qconfig(qconfig: LinearQConfig, *, prefix: str) -> None:
    _validate_qconfig_group_size(qconfig.weight, f"{prefix}.weight")
    _validate_qconfig_group_size(qconfig.act, f"{prefix}.act")
    try:
        validate_trainable_linear_qconfig(qconfig)
    except Exception as exc:
        raise SchemaValidateError(
            f"{prefix} is not supported by trainable linear quant: {exc}",
            action="Please fix the qconfig dtype/method or register the required TLQ kernel",
        ) from exc


def _validate_operations(config: Any) -> None:
    registered = set(registered_tlq_op_types())
    for i, op_config in enumerate(config.operations):
        op_type = op_config.type
        if op_type not in registered:
            raise SchemaValidateError(
                f"operations[{i}].type={op_type!r} is not a registered TLQ op; "
                f"available types: {sorted(registered)}",
                action="Please use a supported operation type from the TLQ op registry",
            )


def _validate_train_config(config: Any) -> None:
    amp_dtype = config.train_config.amp_dtype
    if amp_dtype not in _SUPPORTED_AMP_DTYPES:
        raise SchemaValidateError(
            f"train_config.amp_dtype={amp_dtype!r} is not supported; "
            f"expected one of {sorted(_SUPPORTED_AMP_DTYPES)}",
            action="Set train_config.amp_dtype to 'float16' or 'bfloat16'",
        )


def _validate_strategies(config: Any) -> None:
    if not config.strategies:
        raise SchemaValidateError(
            "strategies field cannot be empty, at least one quantization strategy must be configured",
            action="Please add at least one QuantStrategyConfig to the strategies field",
        )
    for i, strategy in enumerate(config.strategies):
        _validate_linear_qconfig(strategy.qconfig, prefix=f"strategies[{i}].qconfig")


def validate_tlq_processor_config(config: Any) -> None:
    """Validate ``TrainableLinearQuantProcessorConfig`` at load time."""
    _validate_operations(config)
    _validate_train_config(config)
    _validate_strategies(config)


__all__ = ["validate_tlq_processor_config"]
