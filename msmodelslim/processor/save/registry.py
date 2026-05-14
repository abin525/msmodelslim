#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from __future__ import annotations

from typing import Any, Dict, Literal, Type, get_args, get_origin

from msmodelslim.format.interface import IFormat, QuantFormatConfig
from msmodelslim.format.quant_format import QuantFormat

_REGISTRY: Dict[Type[QuantFormatConfig], Type[QuantFormat]] = {}


def register_quant_format(config_cls: Type[QuantFormatConfig], format_cls: Type[QuantFormat]) -> None:
    """Register mapping: YAML ``type`` config class → ``QuantFormat`` subclass."""
    _REGISTRY[config_cls] = format_cls


def create_quant_format(model: Any, config: Any, adapter: object, **kwargs: Any) -> IFormat:
    key = type(config.format)
    format_cls = _REGISTRY.get(key)
    if format_cls is None:
        names = ", ".join(sorted(c.__name__ for c in _REGISTRY))
        raise TypeError(
            f"No quant save format registered for config type {key.__name__}. "
            f"Registered config types: {names or '(none)'}"
        )
    return format_cls(model, config, adapter, **kwargs)


def _accepted_values(field: Any) -> set[Any]:
    annotation = getattr(field, "annotation", None)
    if get_origin(annotation) is Literal:
        return set(get_args(annotation))
    return {field.default}


def parse_save_config(data: dict[str, Any]) -> QuantFormatConfig:
    cfg_type = data.get("type")
    for config_cls in _REGISTRY.keys():
        fields = getattr(config_cls, "model_fields", {})
        type_field = fields.get("type")
        if type_field is None:
            continue
        accepted_formats = _accepted_values(type_field)
        if cfg_type in accepted_formats:
            return config_cls.model_validate(data)
    names = ", ".join(sorted(c.__name__ for c in _REGISTRY))
    raise TypeError(
        f"No quant save config parser registered for type={cfg_type!r}. "
        f"Registered config classes: {names or '(none)'}"
    )



__all__ = [
    "register_quant_format",
    "create_quant_format",
    "parse_save_config",
]
