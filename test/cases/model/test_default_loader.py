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
from types import SimpleNamespace
from unittest.mock import Mock, patch
from importlib.metadata import EntryPoints

import pytest

from msmodelslim.model.default.default_loader import DefaultModelAdapterLoader
from msmodelslim.utils.exception import UnsupportedError, VersionError


def test_precheck_should_merge_metadata_and_config_with_config_priority():
    loader = DefaultModelAdapterLoader()
    loader._require_packages = {
        "torch": ">=2.0",
        "transformers": ">=4.56",
    }
    plugin_name = "msmodelslim.model_adapter.plugins:GLM-4.5-w8a8"

    config_requirements = {
        "transformers": "==4.57.3",
        "accelerate": ">=0.30",
    }

    with patch("msmodelslim.model.plugin_factory.base_loader.msmodelslim_config",
               SimpleNamespace(model_adapter_dependencies={plugin_name: config_requirements})):
        with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.set_plugin") as mock_set_plugin:
            with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.check_plugin"):
                loader.precheck(
                    model_type="GLM-4.5-w8a8",
                    model_path=Path("/tmp/path"),
                )

    merged_requirements = mock_set_plugin.call_args[0][1]
    assert merged_requirements["torch"] == ">=2.0"
    assert merged_requirements["transformers"] == "==4.57.3"
    assert merged_requirements["accelerate"] == ">=0.30"


def test_precheck_should_fallback_when_metadata_missing():
    loader = DefaultModelAdapterLoader()

    with patch("msmodelslim.model.plugin_factory.base_loader.msmodelslim_config",
               SimpleNamespace(model_adapter_dependencies={})):
        with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.set_plugin") as mock_set_plugin:
            with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.check_plugin"):
                loader.precheck(
                    model_type="fallback-model",
                    model_path=Path("/tmp/path"),
                )

    plugin_name, requirements = mock_set_plugin.call_args[0]
    assert plugin_name == "msmodelslim.model_adapter.plugins:fallback-model"
    assert requirements == {}


def test_load_adapter_class_should_keep_post_import_decorator_check():
    loader = DefaultModelAdapterLoader()
    adapter_entry_point = Mock()
    adapter_entry_point.name = "test-model"

    class DummyAdapter:
        _require_packages = {"einops": ">=0.8.0"}

    adapter_entry_point.load.return_value = DummyAdapter

    with patch("msmodelslim.model.plugin_factory.base_loader.entry_points") as mock_entry_points:
        mock_entry_points.return_value.select.return_value = EntryPoints([adapter_entry_point])
        with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.set_plugin") as mock_set_plugin:
            with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.check_plugin"):
                adapter_class = loader.load_adapter_class(
                    model_type="test-model",
                    model_path=Path("/tmp/path"),
                )

    assert adapter_class is DummyAdapter
    plugin_name, requirements = mock_set_plugin.call_args[0]
    assert plugin_name == "msmodelslim.model_adapter.plugins:test-model"
    assert requirements == {"einops": ">=0.8.0"}


def test_precheck_should_support_loader_class_decorator_requirements():
    class DecoratedLoader(DefaultModelAdapterLoader):
        _require_packages = {"numpy": ">=1.26"}

    loader = DecoratedLoader()

    with patch("msmodelslim.model.plugin_factory.base_loader.msmodelslim_config",
               SimpleNamespace(model_adapter_dependencies={})):
        with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.set_plugin") as mock_set_plugin:
            with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.check_plugin"):
                loader.precheck(
                    model_type="external-decorated-loader",
                    model_path=Path("/tmp/path"),
                )

    plugin_name, requirements = mock_set_plugin.call_args[0]
    assert plugin_name == "msmodelslim.model_adapter.plugins:external-decorated-loader"
    assert requirements == {"numpy": ">=1.26"}


def test_precheck_should_wrap_dependency_error_when_dependency_check_fails():
    loader = DefaultModelAdapterLoader()
    loader._require_packages = {"numpy": ">=1.26"}

    with patch("msmodelslim.model.plugin_factory.base_loader.msmodelslim_config",
               SimpleNamespace(model_adapter_dependencies={})):
        with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.check_plugin",
                   side_effect=VersionError("dependency mismatch")):
            with pytest.raises(VersionError, match="Dependency check failed for plugin"):
                loader.precheck(
                    model_type="test-model",
                    model_path=Path("/tmp/path"),
                )


@patch("msmodelslim.model.plugin_factory.base_loader.entry_points")
def test_load_adapter_class_should_raise_when_entry_point_missing(mock_entry_points):
    loader = DefaultModelAdapterLoader()
    mock_entry_points.return_value.select.return_value = EntryPoints([])

    with pytest.raises(UnsupportedError, match="No adapter entry point found"):
        loader.load_adapter_class(
            model_type="missing-model",
            model_path=Path("/tmp/path"),
        )
