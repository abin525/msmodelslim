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
"""
类型化工厂类：根据 config 的 TypeField 动态加载对象类并用 config 初始化

使用示例:
    from msmodelslim.utils.plugin.typed_factory import TypedFactory
    from msmodelslim.core.quant_service.interface import QuantServiceConfig
    from msmodelslim.core.quant_service import IQuantService
    
    # 创建工厂实例（entry_point_group 从 QuantServiceConfig 的 plugin_entry 读取）
    factory = TypedFactory[IQuantService](config_base_class=QuantServiceConfig)
    
    # 使用 config 创建对象，返回类型为 IQuantService
    service = factory.create(config, **extra_kwargs)
"""
from typing import Type, TypeVar, Generic

from pydantic import BaseModel

from msmodelslim.utils.exception import ToDoError, UnsupportedError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.plugin.plugin_utils import load_plugin_component_class
from msmodelslim.utils.plugin.typed_config import TypedConfig

T = TypeVar('T', bound=object)


class TypedFactory(Generic[T]):
    """
    类型化工厂类：根据 config 的 TypeField 动态加载对象类并用 config 初始化
    
    使用示例:
        from msmodelslim.utils.plugin.typed_factory import TypedFactory
        from msmodelslim.core.quant_service.interface import QuantServiceConfig
        from msmodelslim.core.quant_service import IQuantService
        
        # 创建工厂实例（entry_point_group 从 config_base_class 的 plugin_entry 读取）
        factory = TypedFactory[IQuantService](config_base_class=QuantServiceConfig)
        service = factory.create(quant_service_config, **extra_kwargs)
    """

    def __init__(self, config_base_class: Type[BaseModel]):
        """
        初始化类型化工厂。entry_point_group 从 config_base_class（须经 @TypedConfig.plugin_entry 装饰）读取。
        
        Args:
            config_base_class: 配置基类，须经 @TypedConfig.plugin_entry 装饰以提供 _entry_point_group
        """
        self.config_base_class = config_base_class
        self.type_field = TypedConfig.detect_type_field(config_base_class)
        self.entry_point_group = getattr(config_base_class, "_entry_point_group", None)
        if not self.entry_point_group:
            raise ToDoError(
                f"Config base class {config_base_class.__name__} must be decorated with "
                f"@TypedConfig.plugin_entry(entry_point_group=...) to provide _entry_point_group."
            )

    def create(self, config: BaseModel, **kwargs) -> T:
        """
        根据 config 创建对象实例
        
        Args:
            config: 配置对象，必须包含 TypeField 字段
            **kwargs: 传递给对象类 __init__ 的额外关键字参数
        
        Returns:
            动态加载的类实例
        """
        # 验证 config 类型
        if not isinstance(config, self.config_base_class):
            raise UnsupportedError(
                f"Config must be an instance of {self.config_base_class.__name__}, "
                f"got {type(config).__name__}"
            )

        # 从 config 中获取类型字段值
        plugin_type = getattr(config, self.type_field, None)
        if not plugin_type:
            raise ToDoError(f"Attr {self.type_field} is required in the configuration")

        plugin_class = load_plugin_component_class(self.entry_point_group, plugin_type)

        # 使用 config 和额外参数初始化对象
        # 首先尝试将 config 作为第一个参数传递
        try:
            instance = plugin_class(config, **kwargs)
        except TypeError:
            # 如果直接传递 config 失败，尝试将 config 作为关键字参数传递
            try:
                instance = plugin_class(config=config, **kwargs)
            except Exception as e:
                raise ToDoError(
                    f"Failed to instantiate {plugin_class.__name__} with config. "
                    f"Error: {str(e)}. "
                ) from e

        get_logger().debug(
            "[typed_factory] Successfully created %r instance from config with %r=%r",
            plugin_class.__name__,
            self.type_field,
            plugin_type,
        )

        return instance
