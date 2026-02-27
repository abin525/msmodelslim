#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from typing import Any, List, Type, ClassVar, Union, Set, Literal, get_origin, get_args

from pydantic import BaseModel, ConfigDict, BeforeValidator, TypeAdapter, Field, model_validator, SerializeAsAny
from torch import nn
from typing_extensions import Annotated
from typing_extensions import Self

from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.core.base.processor import BaseProcessor
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.utils.logging import get_logger


class AutoProcessorConfig(BaseModel):
    type: str

    model_config = ConfigDict(extra="forbid")

    _registry: ClassVar[Set[Type[Self]]] = set()

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
        if 'type' not in cls.model_fields:
            raise TypeError(f"Must provide a type field for {cls.__bases__}'s subclass")

        cls._registry.add(cls)
        get_logger().debug(f"Add subclass {cls.__name__} to registry")

        return super().__pydantic_init_subclass__(**kwargs)

    @model_validator(mode='wrap')
    @classmethod
    def _validate_subclass(cls: Type['AutoProcessorConfig'], value: Any, handler: Any) -> 'AutoProcessorConfig':
        # If value is already a validated config instance, return it directly
        if isinstance(value, AutoProcessorConfig):
            return value

        # Configs with 'stage' are dispatched by type+stage (e.g. adapt_rotation stage 1 vs 2)
        stage_cls = _resolve_stage_config_class(value)
        if stage_cls is not None:
            if cls == stage_cls:
                return handler(value)
            return stage_cls.model_validate(value)

        # Configs without stage: use only configs that have no 'stage' field so
        # discriminator 'type' uniquely identifies each choice (stage configs share the same type).
        non_stage_registry = [c for c in cls._registry if 'stage' not in c.model_fields]
        if not non_stage_registry:
            return handler(value)
        union_type = TypeAdapter(Annotated[
                                     Union[tuple(non_stage_registry)],
                                     Field(discriminator='type')
                                 ])
        # 检查 cls 的 type 字段是否是 Literal 且值以 _ 开头
        type_field = cls.model_fields.get('type')
        is_literal_with_underscore = False
        if type_field is not None:
            type_annotation = type_field.annotation
            if get_origin(type_annotation) is Literal:
                literal_args = get_args(type_annotation)
                is_literal_with_underscore = any(
                    isinstance(arg, str) and arg.startswith('_')
                    for arg in literal_args
                )
        if is_literal_with_underscore or cls not in cls._registry:
            # 排除 type 字段以 _ 开头的配置
            return union_type.validate_python(value)
        return handler(value)


def _matches_type_and_stage(
    config_cls: Type['AutoProcessorConfig'],
    type_value: Any,
    stage_value: Any,
) -> bool:
    """True if config_cls has type and stage Literal matching the given values."""
    type_field = config_cls.model_fields.get('type')
    stage_field = config_cls.model_fields.get('stage')
    if not type_field or not stage_field:
        return False
    type_annotation = type_field.annotation
    stage_annotation = stage_field.annotation
    if get_origin(type_annotation) is not Literal or get_origin(stage_annotation) is not Literal:
        return False
    return type_value in get_args(type_annotation) and stage_value in get_args(stage_annotation)


def _resolve_stage_config_class(value: Any) -> Type['AutoProcessorConfig'] | None:
    """
    If value is a dict with 'stage', return the registry config class that matches type+stage.
    Otherwise return None (caller uses normal type-only discriminator).
    """
    if not isinstance(value, dict) or 'stage' not in value:
        return None
    type_value = value.get('type')
    stage_value = value.get('stage')
    for config_cls in AutoProcessorConfig._registry:
        if _matches_type_and_stage(config_cls, type_value, stage_value):
            return config_cls
    return None


def validate_auto_processor_config_list(v: Any) -> List['AutoProcessorConfig']:
    if isinstance(v, list):
        validated_configs = []
        for item in v:
            if isinstance(item, dict):
                stage_cls = _resolve_stage_config_class(item)
                validated_configs.append(
                    stage_cls.model_validate(item) if stage_cls else AutoProcessorConfig.model_validate(item)
                )
            elif isinstance(item, AutoProcessorConfig):
                validated_configs.append(item)
            else:
                raise ValueError(f"Invalid config item type: {type(item)}")
        return validated_configs
    raise ValueError("Expected a list of AutoProcessorConfig or dict")


AutoProcessorConfigList = Annotated[
    List[SerializeAsAny[AutoProcessorConfig]],
    BeforeValidator(validate_auto_processor_config_list)
]


@QABCRegistry.register_abc(dispatch_key=Type[AutoProcessorConfig])
class AutoSessionProcessor(BaseProcessor):
    """
    会话基础处理器。
    """

    def __init__(self, model: nn.Module):
        super().__init__(model)

    def __repr__(self):
        return self.__class__.__name__

    @classmethod
    def from_config(cls, model: nn.Module, config: AutoProcessorConfig, adapter: object, *args, **kwargs) -> Self:
        return QABCRegistry.create(
            AutoSessionProcessor,
            type(config),
            *(model, config, adapter, *args),
            **kwargs,
        )

    def support_distributed(self) -> bool:
        return False

    def is_data_free(self) -> bool:
        return False

    def need_kv_cache(self):
        return False

    def process(self, request: BatchProcessRequest) -> None:
        if self.is_data_free():
            return

        super().process(request)
