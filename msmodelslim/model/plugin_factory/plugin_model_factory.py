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
import json
import re
import sys
from importlib.metadata import entry_points
from pathlib import Path

from msmodelslim.model.interface import IModel, IModelFactory
from msmodelslim.model.plugin_factory.loader_interface import AdapterLoaderInterface
from msmodelslim.utils.config import msmodelslim_config
from msmodelslim.utils.dependency_check import DependencyChecker, get_require_packages
from msmodelslim.utils.exception import UnsupportedError, VersionError
from msmodelslim.utils.logging import get_logger

MODEL_ADAPTER_ENTRY_POINTS = "msmodelslim.model_adapter.plugins"

DEFAULT = "default"
MODEL_TYPE_NORMALIZE_PATTERN = re.compile(r"[^0-9a-z]+")


class PluginModelFactory(IModelFactory):
    _model_map = None

    @classmethod
    def _get_model_map(cls) -> dict:
        if cls._model_map is None:
            if sys.version_info >= (3, 10):
                eps = entry_points().select(group=MODEL_ADAPTER_ENTRY_POINTS)
            else:
                eps = entry_points().get(MODEL_ADAPTER_ENTRY_POINTS, [])
            cls._model_map = {}
            for ep in eps:
                cls._model_map.setdefault(ep.name, []).append(ep)
            get_logger().info(
                f"Found {sum(len(eps) for eps in cls._model_map.values())} model adapters: "
                f"{list(cls._model_map.keys())}"
            )
        return cls._model_map

    @staticmethod
    def _plugin_name(model_type: str) -> str:
        return f"{MODEL_ADAPTER_ENTRY_POINTS}:{model_type}"

    @staticmethod
    def _normalize_model_type(model_type: str) -> str:
        return MODEL_TYPE_NORMALIZE_PATTERN.sub("_", model_type.lower()).strip("_")

    @staticmethod
    def _is_auto_model_type(model_type: str) -> bool:
        return model_type is None or str(model_type).strip().lower() == "auto"

    @staticmethod
    def _load_model_type_from_config(model_path: Path):
        if model_path is None:
            return None

        config_path = Path(model_path) / "config.json"
        if not config_path.is_file():
            return None

        try:
            with config_path.open("r", encoding="utf-8") as f:
                model_config = json.load(f)
        except (OSError, json.JSONDecodeError):
            get_logger().warning("Failed to read model config from %s.", config_path)
            return None

        model_type = model_config.get("model_type")
        if not isinstance(model_type, str) or not model_type.strip():
            return None
        return model_type.strip()

    @classmethod
    def _match_registered_model_type(cls, model_type: str, model_map: dict):
        if model_type in model_map:
            return model_type

        normalized_model_type = cls._normalize_model_type(model_type)
        for registered_model_type in model_map:
            if cls._normalize_model_type(registered_model_type) == normalized_model_type:
                return registered_model_type
        return None

    @classmethod
    def _resolve_model_type(cls, model_type: str, model_path: Path, model_map: dict):
        if not cls._is_auto_model_type(model_type):
            matched_model_type = cls._match_registered_model_type(model_type, model_map)
            if matched_model_type is not None:
                return matched_model_type

        config_model_type = cls._load_model_type_from_config(model_path)
        if config_model_type is None:
            return model_type

        matched_model_type = cls._match_registered_model_type(config_model_type, model_map)
        if matched_model_type is None:
            return model_type

        if model_type != matched_model_type:
            get_logger().info(
                "Using model adapter '%s' detected from config.json model_type '%s'.",
                matched_model_type,
                config_model_type,
            )
        return matched_model_type

    @staticmethod
    def _load_entry_point(entry_point):
        loaded_obj = entry_point.load()
        if isinstance(loaded_obj, type) and issubclass(loaded_obj, AdapterLoaderInterface):
            return loaded_obj()
        return loaded_obj

    def _create_from_adapter_class(
            self,
            adapter_class,
            model_type: str,
            model_name: str,
            model_path: Path,
            trust_remote_code: bool,
    ):
        plugin_name = self._plugin_name(model_type)
        if plugin_name in msmodelslim_config.model_adapter_dependencies:
            DependencyChecker.set_plugin(
                plugin_name,
                msmodelslim_config.model_adapter_dependencies[plugin_name]
            )
        DependencyChecker.set_plugin(plugin_name, get_require_packages(adapter_class))
        DependencyChecker.check_plugin(plugin_name)

        return adapter_class(
            model_type=model_name,
            model_path=model_path,
            trust_remote_code=trust_remote_code,
        )

    def _create_from_entry_points(
            self,
            model_type: str,
            model_name: str,
            model_path: Path,
            trust_remote_code: bool,
            adapter_entry_points: list,
    ) -> IModel:
        first_mismatch_loader = None
        first_version_error = None

        for adapter_entry_point in adapter_entry_points:
            loaded_obj = self._load_entry_point(adapter_entry_point)

            if isinstance(loaded_obj, AdapterLoaderInterface):
                loader = loaded_obj
                try:
                    loader.precheck(model_type=model_type, model_path=model_path)
                except VersionError as e:
                    if first_version_error is None:
                        first_version_error = e
                    continue
                if getattr(loader, "_is_match", True):
                    return loader.load(
                        model_type=model_name,
                        model_path=model_path,
                        trust_remote_code=trust_remote_code,
                    )
                if first_mismatch_loader is None:
                    first_mismatch_loader = loader
                continue

            if isinstance(loaded_obj, type):
                try:
                    return self._create_from_adapter_class(
                        adapter_class=loaded_obj,
                        model_type=model_type,
                        model_name=model_name,
                        model_path=model_path,
                        trust_remote_code=trust_remote_code,
                    )
                except VersionError as e:
                    if first_version_error is None:
                        first_version_error = e
                    continue

            raise UnsupportedError(
                f"Entry point '{model_type}' must resolve to AdapterLoaderInterface "
                f"or adapter class, "
                f"but got {type(loaded_obj)}."
            )

        if first_version_error is not None:
            raise first_version_error

        if first_mismatch_loader is not None:
            return first_mismatch_loader.load(
                model_type=model_name,
                model_path=model_path,
                trust_remote_code=trust_remote_code,
            )

        raise UnsupportedError(f"No usable adapter entry point found for '{model_type}'.")

    def create(
            self,
            model_type: str,
            model_path: Path,
            trust_remote_code: bool = False,
    ) -> IModel:
        model_map = self._get_model_map()
        resolved_model_type = self._resolve_model_type(model_type, model_path, model_map)
        model_name = resolved_model_type

        if resolved_model_type not in model_map:
            if DEFAULT in model_map:
                get_logger().warning(
                    f"Model adapter '{resolved_model_type or 'auto'}' not found, trying default adapter..."
                )
                model_name = model_type if model_type is not None else DEFAULT
                resolved_model_type = DEFAULT
            else:
                raise UnsupportedError(
                    f"No adapter found for '{resolved_model_type or 'auto'}' and no default adapter registered. "
                    f"Registered adapters: {list(model_map.keys())}"
                )
        return self._create_from_entry_points(
            model_type=resolved_model_type,
            model_name=model_name,
            model_path=model_path,
            trust_remote_code=trust_remote_code,
            adapter_entry_points=model_map[resolved_model_type],
        )
