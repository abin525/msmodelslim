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

from msmodelslim.model.default.default_loader import DefaultModelAdapterLoader
from msmodelslim.model.plugin_factory.loader_interface import AdapterLoaderInterface
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger

DEFAULT = "default"
MODEL_LOADER_ENTRY_POINTS = "msmodelslim.model_loader.plugins"


class ModelAdapterLoaderFactory:
    _loader_map = None

    @classmethod
    def _get_loader_map(cls) -> dict:
        if cls._loader_map is None:
            if sys.version_info >= (3, 10):
                eps = entry_points().select(group=MODEL_LOADER_ENTRY_POINTS)
            else:
                eps = entry_points().get(MODEL_LOADER_ENTRY_POINTS, [])
            cls._loader_map = {ep.name: ep for ep in eps}
            get_logger().info(
                f"Found {len(cls._loader_map)} model loaders: "
                f"{list(cls._loader_map.keys())}"
            )
        return cls._loader_map

    @classmethod
    def create(cls, model_type: str) -> AdapterLoaderInterface:
        loader_map = cls._get_loader_map()
        selected_loader = model_type

        if selected_loader not in loader_map:
            if DEFAULT in loader_map:
                selected_loader = DEFAULT
            else:
                # Use built-in default loader as ultimate compatibility fallback.
                return DefaultModelAdapterLoader()

        loader_obj = loader_map[selected_loader].load()
        if isinstance(loader_obj, type):
            return loader_obj()
        if isinstance(loader_obj, AdapterLoaderInterface):
            return loader_obj

        raise UnsupportedError(
            f"Loader '{selected_loader}' must resolve to an AdapterLoaderInterface "
            f"class or instance, but got {type(loader_obj)}."
        )
