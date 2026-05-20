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
from typing import Dict

from msmodelslim.model.plugin_factory.loader_interface import AdapterLoaderInterface
from msmodelslim.utils.config import msmodelslim_config
from msmodelslim.utils.dependency_check import (
    DependencyChecker,
    get_require_packages,
)
from msmodelslim.utils.exception import UnsupportedError, VersionError

MODEL_ADAPTER_ENTRY_POINTS = "msmodelslim.model_adapter.plugins"


class BaseModelAdapterLoader(AdapterLoaderInterface):
    """
    Common helper base for model adapter loaders.
    Subclasses still implement lifecycle methods:
      - precheck(model_type, model_path)
      - load_adapter_class(model_type, model_path)
    """

    @staticmethod
    def plugin_name(model_type: str) -> str:
        return f"{MODEL_ADAPTER_ENTRY_POINTS}:{model_type}"

    def get_loader_requirements(self) -> Dict[str, str]:
        return get_require_packages(self)

    @staticmethod
    def check_requirements(
            plugin_name: str,
            requirements: Dict[str, str],
    ) -> None:
        DependencyChecker.set_plugin(plugin_name, requirements)
        try:
            DependencyChecker.check_plugin(plugin_name)
        except VersionError as exc:
            raise VersionError(
                f"Dependency check failed for plugin '{plugin_name}': {exc}"
            ) from exc

    @staticmethod
    def _get_adapter_map() -> dict:
        if sys.version_info >= (3, 10):
            eps = entry_points().select(group=MODEL_ADAPTER_ENTRY_POINTS)
        else:
            eps = entry_points().get(MODEL_ADAPTER_ENTRY_POINTS, [])
        return {ep.name: ep for ep in eps}

    def _resolve_adapter_entry_point(self, model_type: str):
        adapter_map = self._get_adapter_map()
        if model_type not in adapter_map:
            raise UnsupportedError(
                f"No adapter entry point found for '{model_type}'. "
                f"Registered adapters: {list(adapter_map.keys())}"
            )
        return adapter_map[model_type]

    def precheck(
            self,
            model_type: str,
            model_path: Path,
    ) -> None:
        del model_path
        plugin_name = self.plugin_name(model_type)

        dependency_map = getattr(msmodelslim_config, "model_adapter_dependencies", {})
        if not isinstance(dependency_map, dict):
            dependency_map = {}
        config_requirements = dependency_map.get(plugin_name, {})
        if not isinstance(config_requirements, dict):
            config_requirements = {}

        loader_requirements = self.get_loader_requirements()

        # Priority: loader decorator < platform config.
        merged_requirements = dict(loader_requirements)
        merged_requirements.update(config_requirements)

        self.check_requirements(
            plugin_name=plugin_name,
            requirements=merged_requirements,
        )

    def load_adapter_class(
            self,
            model_type: str,
            model_path: Path,
    ) -> type:
        del model_path
        adapter_entry_point = self._resolve_adapter_entry_point(model_type)
        adapter_class = adapter_entry_point.load()
        plugin_name = self.plugin_name(model_type)
        self.check_requirements(
            plugin_name=plugin_name,
            requirements=get_require_packages(adapter_class),
        )
        return adapter_class
