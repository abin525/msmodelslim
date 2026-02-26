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
            # Already validated instance, return as-is
            return value
        
        # If value has 'stage' field, use type + stage to match config class
        if isinstance(value, dict) and 'stage' in value:
            config_type = value.get('type')
            stage_value = value.get('stage')
            
            # Find config class that matches both type and stage
            for config_cls in cls._registry:
                type_field = config_cls.model_fields.get('type')
                stage_field = config_cls.model_fields.get('stage')
                
                # Check if type matches
                type_matches = False
                if type_field:
                    type_annotation = type_field.annotation
                    if get_origin(type_annotation) is Literal:
                        literal_args = get_args(type_annotation)
                        if config_type in literal_args:
                            type_matches = True
                
                # Check if stage matches
                stage_matches = False
                if stage_field:
                    stage_annotation = stage_field.annotation
                    if get_origin(stage_annotation) is Literal:
                        stage_args = get_args(stage_annotation)
                        if stage_value in stage_args:
                            stage_matches = True
                
                # If both type and stage match, use this config class
                # Use __pydantic_validator__ directly to avoid recursion
                if type_matches and stage_matches:
                    if cls == config_cls:
                        # If we're already validating the target class, use handler to avoid recursion
                        return handler(value)
                    else:
                        # Use the config class's validator directly, bypassing _validate_subclass
                        return config_cls.__pydantic_validator__.validate_python(value)
            
            # If no match found with stage, fall through to standard validation
        
        # Standard validation: filter out configs with stage field to avoid discriminator conflict
        # Configs without stage field work normally (backward compatible)
        filtered_registry = []
        for config_cls in cls._registry:
            # Exclude configs that have stage field (they are handled above)
            if 'stage' not in config_cls.model_fields:
                filtered_registry.append(config_cls)
        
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
        
        # For configs without stage field, use standard discriminator-based union validation
        if filtered_registry:
            union_type = TypeAdapter(Annotated[
                                         Union[tuple(filtered_registry)],
                                         Field(discriminator='type')
                                     ])
            if is_literal_with_underscore or cls not in cls._registry:
                # 排除 type 字段以 _ 开头的配置
                return union_type.validate_python(value)
        
        # If we reach here, use handler for standard validation
        return handler(value)


def _find_config_class_by_type_and_stage(config_type: str, stage_value: Any) -> Type['AutoProcessorConfig'] | None:
    """Find config class that matches both type and stage fields."""
    for config_cls in AutoProcessorConfig._registry:
        type_field = config_cls.model_fields.get('type')
        stage_field = config_cls.model_fields.get('stage')
        
        # Check if type matches
        type_matches = False
        if type_field:
            type_annotation = type_field.annotation
            if get_origin(type_annotation) is Literal:
                literal_args = get_args(type_annotation)
                type_matches = config_type in literal_args
        
        # Check if stage matches
        stage_matches = False
        if stage_field:
            stage_annotation = stage_field.annotation
            if get_origin(stage_annotation) is Literal:
                stage_args = get_args(stage_annotation)
                stage_matches = stage_value in stage_args
        
        if type_matches and stage_matches:
            return config_cls
    
    return None


def validate_auto_processor_config_list(v: Any) -> List['AutoProcessorConfig']:
    """Validate and convert a list of config items to AutoProcessorConfig instances."""
    if not isinstance(v, list):
        raise ValueError("Expected a list of AutoProcessorConfig or dict")
    
    validated_configs = []
    for item in v:
        # Already a validated instance, return as-is
        if isinstance(item, AutoProcessorConfig):
            validated_configs.append(item)
            continue
        
        # Must be a dict to validate
        if not isinstance(item, dict):
            raise ValueError(f"Invalid config item type: {type(item)}, expected dict or AutoProcessorConfig")
        
        # Handle configs with stage field using type + stage matching
        if 'stage' in item:
            config_type = item.get('type')
            stage_value = item.get('stage')
            config_cls = _find_config_class_by_type_and_stage(config_type, stage_value)
            
            if config_cls:
                # Use validator directly to avoid recursion and union validation
                validated_configs.append(config_cls.__pydantic_validator__.validate_python(item))
                continue
            # No match found, fall through to standard validation
        
        # Standard validation for configs without stage field
        validated_configs.append(AutoProcessorConfig.model_validate(item))
    
    return validated_configs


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
