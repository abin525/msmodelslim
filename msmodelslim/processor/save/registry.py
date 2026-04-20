#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
保存格式注册表。

processor/save 只维护「Config 类型 → QuantFormat 子类」映射。
映射由 msmodelslim.format.save_registration 在 import 时注入。
"""

from __future__ import annotations

from typing import Any, Dict, Type

from msmodelslim.format.interface import IFormat, QuantFormatConfig
from msmodelslim.format.quant_format import QuantFormat

_REGISTRY: Dict[Type[QuantFormatConfig], Type[QuantFormat]] = {}


def register_quant_format(config_cls: Type[QuantFormatConfig], format_cls: Type[QuantFormat]) -> None:
    """注册：YAML ``type`` 对应的 Config 类 → QuantFormat 子类。"""
    _REGISTRY[config_cls] = format_cls


def create_quant_format(model: Any, config: Any, adapter: object, **kwargs: Any) -> IFormat:
    """根据已解析的 save 配置实例化保存格式（:class:`~msmodelslim.core.quant_service.interface.IFormat`）。"""
    key = type(config)
    format_cls = _REGISTRY.get(key)
    if format_cls is None:
        names = ", ".join(sorted(c.__name__ for c in _REGISTRY))
        raise TypeError(
            f"No quant save format registered for config type {key.__name__}. "
            f"Registered config types: {names or '(none)'}"
        )
    return format_cls(model, config, adapter, **kwargs)


def parse_save_config(data: dict[str, Any]) -> QuantFormatConfig:
    """根据字典中的 ``type`` + ``format`` 解析为对应的 format 配置对象。"""
    cfg_type = data.get("type")
    cfg_format = data.get("format")
    for config_cls in _REGISTRY.keys():
        fields = getattr(config_cls, "model_fields", {})
        type_field = fields.get("type")
        format_field = fields.get("format")
        if type_field is None or format_field is None:
            continue
        default_type = type_field.default
        default_format = format_field.default
        if cfg_type == default_type and cfg_format == default_format:
            return config_cls.model_validate(data)
    names = ", ".join(sorted(c.__name__ for c in _REGISTRY))
    raise TypeError(
        f"No quant save config parser registered for type={cfg_type!r}, format={cfg_format!r}. "
        f"Registered config classes: {names or '(none)'}"
    )


def bind_quant_save_processor(processor_cls: Type[Any]) -> None:
    """将统一保存处理器类一次性注册到 QABCRegistry，与所有已注册的 save Config 类型关联。"""
    from msmodelslim.ir.qal.qregistry import QABCRegistry
    from msmodelslim.processor.base import AutoSessionProcessor

    keys = list(_REGISTRY.keys())
    if not keys:
        return
    QABCRegistry.multi_register(dispatch_key=keys, abc_type=AutoSessionProcessor)(processor_cls)


__all__ = [
    "register_quant_format",
    "create_quant_format",
    "parse_save_config",
    "bind_quant_save_processor",
]
