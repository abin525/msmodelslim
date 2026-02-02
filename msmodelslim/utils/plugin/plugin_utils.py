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
插件工具函数：提供插件加载的共用逻辑
"""
import sys
import traceback
from importlib.metadata import entry_points
from typing import Type, Tuple, Dict
from pydantic import BaseModel

from msmodelslim.utils.exception import ToDoError, UnsupportedError
from msmodelslim.utils.logging import get_logger


def get_entry_points(group_name: str):
    """获取 entry_points，兼容不同 Python 版本"""
    if sys.version_info >= (3, 10):
        return entry_points().select(group=group_name)
    return entry_points().get(group_name, [])


# 全局插件注册表：存储函数式插件返回的配置类和组件类
# 结构: {entry_point_group: {plugin_type: (config_class, component_class)}}
_PLUGIN_REGISTRY: Dict[str, Dict[str, Tuple[Type, Type]]] = {}


def register_plugin_pair(
        entry_point_group: str,
        plugin_type: str,
        config_class: Type[BaseModel],
        component_class: Type
) -> None:
    """
    注册配置类和组件类到插件表中
    
    Args:
        entry_point_group: entry_point 组名
        plugin_type: 插件类型字符串
        config_class: 配置类
        component_class: 组件类
    """
    if entry_point_group not in _PLUGIN_REGISTRY:
        _PLUGIN_REGISTRY[entry_point_group] = {}
    
    _PLUGIN_REGISTRY[entry_point_group][plugin_type] = (config_class, component_class)
    get_logger().debug(
        "[plugin_utils] Registered plugin pair %r in group %r: config=%r, component=%r",
        plugin_type,
        entry_point_group,
        config_class.__name__,
        component_class.__name__,
    )


def load_plugin_function(
        entry_point_group: str,
        plugin_type: str
) -> Tuple[Type, Type]:
    """
    加载函数式插件，函数返回配置类和组件类并注册到插件表中
    
    Args:
        entry_point_group: entry_point 组名
        plugin_type: 插件类型字符串
        
    Returns:
        (配置类, 组件类) 元组
    """
    # 首先检查注册表中是否已有
    if entry_point_group in _PLUGIN_REGISTRY:
        if plugin_type in _PLUGIN_REGISTRY[entry_point_group]:
            config_class, component_class = _PLUGIN_REGISTRY[entry_point_group][plugin_type]
            get_logger().debug(
                "[plugin_utils] Load plugin pair %r from registry (group %r)",
                plugin_type,
                entry_point_group,
            )
            return config_class, component_class
    
    # 从 entry_points 加载插件函数
    for entry in get_entry_points(entry_point_group):
        if entry.name != plugin_type:
            continue

        try:
            plugin_func = entry.load()
            
            # 检查是否是函数（类也是 callable，所以需要排除类）
            if not callable(plugin_func) or isinstance(plugin_func, type):
                error_msg = f"Plugin {plugin_type} is not a function (expected a function, got {type(plugin_func).__name__})"
                get_logger().error(
                    "[plugin_utils] Plugin %r from group %r is not a function",
                    plugin_type,
                    entry_point_group,
                )
                raise ToDoError(error_msg)
            
            # 调用函数获取配置类和组件类
            result = plugin_func()
            
            # 检查返回值格式
            if not isinstance(result, (tuple, list)) or len(result) != 2:
                error_msg = f"Plugin function {plugin_type} must return a tuple of (config_class, component_class)"
                get_logger().error(
                    "[plugin_utils] Plugin function %r from group %r returned invalid format: %r",
                    plugin_type,
                    entry_point_group,
                    result,
                )
                raise ToDoError(error_msg)
            
            config_class, component_class = result
            
            # 验证配置类是 BaseModel 的子类
            if not issubclass(config_class, BaseModel):
                error_msg = f"Config class {config_class.__name__} is not a subclass of BaseModel"
                get_logger().error(
                    "[plugin_utils] Config class %r from plugin %r is not a subclass of BaseModel",
                    config_class.__name__,
                    plugin_type,
                )
                raise ToDoError(error_msg)
            
            # 注册到插件表
            register_plugin_pair(entry_point_group, plugin_type, config_class, component_class)
            
            get_logger().debug(
                "[plugin_utils] Load plugin function %r from group %r success!",
                plugin_type,
                entry_point_group,
            )
            return config_class, component_class
            
        except Exception as e:
            error_msg = f"{str(e)}\n{traceback.format_exc()}"
            get_logger().error(
                "[plugin_utils] Failed to load plugin function %r from group %r: %r",
                plugin_type,
                entry_point_group,
                e,
            )
            raise ToDoError(
                f"Plugin function for type '{plugin_type}' in group '{entry_point_group}' failed to load:\n{error_msg}"
            ) from e

    raise UnsupportedError(
        f"No plugin found for type '{plugin_type}' in group '{entry_point_group}'.",
        action=f"Please install plugin before using."
    )


def load_plugin_config_class(
        entry_point_group: str,
        plugin_type: str
) -> Type[BaseModel]:
    """
    加载插件配置类
    
    插件必须通过函数式注册，函数返回配置类和组件类的元组。
    此函数返回配置类。
    
    Args:
        entry_point_group: entry_point 组名
        plugin_type: 插件类型字符串
        
    Returns:
        配置类（BaseModel 的子类）
    """
    config_class, _ = load_plugin_function(entry_point_group, plugin_type)
    return config_class


def load_plugin_component_class(
        entry_point_group: str,
        plugin_type: str
) -> Type:
    """
    加载插件组件类
    
    插件必须通过函数式注册，函数返回配置类和组件类的元组。
    此函数返回组件类。
    
    Args:
        entry_point_group: entry_point 组名
        plugin_type: 插件类型字符串
        
    Returns:
        组件类
    """
    _, component_class = load_plugin_function(entry_point_group, plugin_type)
    return component_class
