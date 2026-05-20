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

from msmodelslim.model.default.default_loader import DefaultModelAdapterLoader
from msmodelslim.model.interface import IModel, IModelFactory
from msmodelslim.model.plugin_factory.loader_interface import AdapterLoaderInterface
from msmodelslim.utils.dependency_check import get_require_packages
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger

MODEL_ADAPTER_ENTRY_POINTS = "msmodelslim.model_adapter.plugins"

DEFAULT = "default"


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
            get_logger().info(
                f"Found {len(cls._model_map)} model adapters: "
                f"{list(cls._model_map.keys())}"
            )
        return cls._model_map

    @staticmethod
    def _is_loader_entry_point(adapter_entry_point) -> bool:
        value = str(getattr(adapter_entry_point, "value", ""))
        if ":" not in value:
            return False
        symbol = value.rsplit(":", 1)[-1]
        return symbol.lower().endswith("loader")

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
        adapter_entry_point = model_map[model_type]

        if self._is_loader_entry_point(adapter_entry_point):
            loader_obj = adapter_entry_point.load()
            if isinstance(loader_obj, type):
                loader = loader_obj()
            elif isinstance(loader_obj, AdapterLoaderInterface):
                loader = loader_obj
            else:
                raise UnsupportedError(
                    f"Entry point '{model_type}' is marked as loader but resolves to "
                    f"{type(loader_obj)}."
                )
            if not isinstance(loader, AdapterLoaderInterface):
                raise UnsupportedError(
                    f"Loader '{model_type}' must implement AdapterLoaderInterface, "
                    f"but got {type(loader)}."
                )
            loader.precheck(model_type=model_type, model_path=model_path)
            adapter_class = loader.load_adapter_class(model_type=model_type, model_path=model_path)
        else:
            loader = DefaultModelAdapterLoader()
            loader.precheck(model_type=model_type, model_path=model_path)
            adapter_class = adapter_entry_point.load()
            loader.check_requirements(
                plugin_name=loader.plugin_name(model_type),
                requirements=get_require_packages(adapter_class),
            )

        adapter_instance = adapter_class(
            model_type=model_name,
            model_path=model_path,
            trust_remote_code=trust_remote_code,
        )
        return adapter_instance
