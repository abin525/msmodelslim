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
import sys
from importlib.metadata import entry_points
from pathlib import Path

from msmodelslim.model.interface import IModel, IModelFactory
from msmodelslim.utils.config import msmodelslim_config
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.dependency_check import DependencyChecker, get_require_packages

MODEL_ADAPTER_ENTRY_POINTS = "msmodelslim.model_adapter.plugins"

DEFAULT = "default"


def _merge_dynamic_entry_points(model_map: dict) -> None:
    """pip -e 模式下从 config.ini 动态发现新增的模型适配器。

    entry_points 只在 pip install 时注册一次, 修改 config.ini 新增适配器后
    需要动态发现, 避免反复 pip install -e。
    """
    from configparser import ConfigParser
    from importlib.metadata import EntryPoint
    import os

    try:
        import msmodelslim.config as _cfg
        config_path = os.path.join(_cfg.__path__[0], 'config.ini')
    except (ImportError, AttributeError):
        return

    if not os.path.exists(config_path):
        return

    cfg = ConfigParser()
    cfg.read(config_path)

    if not cfg.has_section("ModelAdapterEntryPoints"):
        return

    entry_section = cfg["ModelAdapterEntryPoints"]
    for group, models in cfg.items("ModelAdapter"):
        if group not in entry_section:
            continue
        entry_point = entry_section[group]
        for model in (m.strip() for m in models.split(",")):
            if model not in model_map:
                model_map[model] = EntryPoint(
                    name=model,
                    group=MODEL_ADAPTER_ENTRY_POINTS,
                    value=entry_point,
                )
                get_logger().debug(
                    f"Dynamic entry_point: {model}={entry_point} (from config.ini)"
                )


class PluginModelFactory(IModelFactory):
    _model_map = None

    @classmethod
    def _get_model_map(cls) -> dict:
        if cls._model_map is None:
            if sys.version_info >= (3, 10):
                eps = entry_points().select(group=MODEL_ADAPTER_ENTRY_POINTS)
            else:
                eps = entry_points().get(MODEL_ADAPTER_ENTRY_POINTS, [])
            cls._model_map = {ep.name: ep for ep in eps}

            # pip -e 模式下动态读取 config.ini 中新增的模型适配器
            # entry_points 只在安装时注册一次, config.ini 修改后需动态发现
            _merge_dynamic_entry_points(cls._model_map)

            get_logger().info(
                f"Found {len(cls._model_map)} model adapters: "
                f"{list(cls._model_map.keys())}"
            )
        return cls._model_map

    @classmethod
    def _check_plugin_require_packages(cls, model_type: str, adapter_class: type):
        plugin_name = f"{MODEL_ADAPTER_ENTRY_POINTS}:{model_type}"

        if plugin_name in msmodelslim_config.model_adapter_dependencies:
            DependencyChecker.set_plugin(plugin_name,
                                         msmodelslim_config.model_adapter_dependencies[plugin_name])
        DependencyChecker.set_plugin(plugin_name, get_require_packages(adapter_class))
        DependencyChecker.check_plugin(plugin_name)

    def create(
            self,
            model_type: str,
            model_path: Path,
            trust_remote_code: bool = False,
    ) -> IModel:
        model_map = self._get_model_map()
        model_name = model_type

        if model_type not in model_map:
            if DEFAULT in model_map:
                get_logger().warning(
                    f"Model adapter '{model_type}' not found, trying default adapter..."
                )
                model_type = DEFAULT
            else:
                raise UnsupportedError(
                    f"No adapter found for '{model_type}' and no default adapter registered. "
                    f"Registered adapters: {list(model_map.keys())}"
                )

        adapter_class = model_map[model_type].load()

        self._check_plugin_require_packages(model_type, adapter_class)

        adapter_instance = adapter_class(
            model_type=model_name,
            model_path=model_path,
            trust_remote_code=trust_remote_code,
        )
        return adapter_instance
