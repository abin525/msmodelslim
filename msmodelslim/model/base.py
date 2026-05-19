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

from pathlib import Path
from typing import Dict

from .interface import IModelAdapterLoader
from .interface_hub import IModel
from msmodelslim.utils.dependency_check import (
    DependencyChecker,
    get_require_packages_from_target,
)
from msmodelslim.utils.exception import VersionError


class BaseModelAdapter(IModel):

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._model_type = model_type
        self._model_path = model_path
        self._trust_remote_code = trust_remote_code

    @property
    def model_type(self) -> str:
        return self._model_type

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def trust_remote_code(self) -> bool:
        return self._trust_remote_code

    @model_type.setter
    def model_type(self, model_type: str):
        self._model_type = model_type

    @model_path.setter
    def model_path(self, model_path: Path):
        self._model_path = model_path

    @trust_remote_code.setter
    def trust_remote_code(self, trust_remote_code: bool):
        self._trust_remote_code = trust_remote_code


MODEL_ADAPTER_ENTRY_POINTS = "msmodelslim.model_adapter.plugins"


class BaseModelAdapterLoader(IModelAdapterLoader):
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
        return get_require_packages_from_target(self)

    @staticmethod
    def check_requirements_with_source(
            plugin_name: str,
            requirements: Dict[str, str],
            source: str,
    ) -> None:
        DependencyChecker.set_plugin(plugin_name, requirements)
        try:
            DependencyChecker.check_plugin(plugin_name)
        except VersionError as exc:
            raise VersionError(
                f"Dependency check failed from '{source}' for plugin '{plugin_name}': {exc}"
            ) from exc
