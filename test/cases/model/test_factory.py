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
from pathlib import Path
from unittest.mock import Mock, patch
from importlib.metadata import EntryPoints, EntryPoint
import pytest

from msmodelslim.model.plugin_factory import PluginModelFactory, DEFAULT
from msmodelslim.model.plugin_factory.loader_interface import AdapterLoaderInterface
from msmodelslim.utils.exception import UnsupportedError, VersionError


class DummyAdapter:
    def __init__(self, model_type, model_path, trust_remote_code):
        self.model_type = model_type
        self.model_path = model_path
        self.trust_remote_code = trust_remote_code


def make_entry_point(name):
    ep = Mock(spec=EntryPoint)
    ep.name = name
    ep.load.return_value = DummyAdapter
    return ep


def make_loader_entry_point(name, loader_cls):
    ep = Mock(spec=EntryPoint)
    ep.name = name
    ep.load.return_value = loader_cls
    return ep


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.DependencyChecker.check_plugin")
@patch("msmodelslim.model.plugin_factory.plugin_model_factory.DependencyChecker.set_plugin")
@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
def test_create_valid_model(mock_plugin_entry_points, mock_set_plugin, mock_check_plugin):
    mock_check_plugin.return_value = None
    PluginModelFactory._model_map = None
    ep = make_entry_point("deepseek")
    eps = EntryPoints([ep])
    mock_plugin_entry_points.return_value.select.return_value = eps

    model = PluginModelFactory().create("deepseek", Path("/tmp/path"))

    ep.load.assert_called_once()
    mock_set_plugin.assert_called_once()
    mock_check_plugin.assert_called_once()
    assert isinstance(model, DummyAdapter)
    assert model.model_type == "deepseek"


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
@patch("msmodelslim.model.plugin_factory.plugin_model_factory.get_logger")
@patch("msmodelslim.model.plugin_factory.plugin_model_factory.DependencyChecker.check_plugin")
@patch("msmodelslim.model.plugin_factory.plugin_model_factory.DependencyChecker.set_plugin")
def test_create_fallback_default(mock_set_plugin, mock_check_plugin, mock_logger, mock_adapter_entry_points):
    # Only default exists
    PluginModelFactory._model_map = None
    ep_default = make_entry_point(DEFAULT)
    eps = EntryPoints([ep_default])
    mock_adapter_entry_points.return_value.select.return_value = eps
    mock_check_plugin.return_value = None

    model = PluginModelFactory().create("not_exist", Path("/tmp/path"))

    mock_logger().warning.assert_called_once()
    mock_set_plugin.assert_called_once()
    assert model.model_type == "not_exist"


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
@patch("msmodelslim.model.plugin_factory.plugin_model_factory.DependencyChecker.check_plugin")
@patch("msmodelslim.model.plugin_factory.plugin_model_factory.DependencyChecker.set_plugin")
def test_create_with_none_model_type_should_use_default_name(
    mock_set_plugin, mock_check_plugin, mock_adapter_entry_points
):
    PluginModelFactory._model_map = None
    ep_default = make_entry_point(DEFAULT)
    mock_adapter_entry_points.return_value.select.return_value = EntryPoints([ep_default])
    mock_check_plugin.return_value = None

    model = PluginModelFactory().create(None, Path("/tmp/path"))

    mock_set_plugin.assert_called_once()
    assert isinstance(model, DummyAdapter)
    assert model.model_type == DEFAULT


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
def test_no_adapter_registered_should_raise(mock_entry_points):
    # No adapters at all
    PluginModelFactory._model_map = None
    eps = EntryPoints([])
    mock_entry_points.return_value.select.return_value = eps

    with pytest.raises(UnsupportedError):
        PluginModelFactory().create("not_exist", Path("/tmp/path"))


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.DependencyChecker.check_plugin")
@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
def test_adapter_entrypoint_should_load_before_dependency_check(mock_adapter_entry_points, mock_check_plugin):
    PluginModelFactory._model_map = None

    ep_adapter = make_entry_point("deepseek")
    mock_adapter_entry_points.return_value.select.return_value = EntryPoints([ep_adapter])
    mock_check_plugin.side_effect = VersionError("dependency mismatch")

    with pytest.raises(VersionError):
        PluginModelFactory().create("deepseek", Path("/tmp/path"))

    ep_adapter.load.assert_called_once()


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
def test_create_loader_entrypoint_should_use_loader_flow(mock_adapter_entry_points):
    PluginModelFactory._model_map = None

    class DummyLoader(AdapterLoaderInterface):
        def precheck(self, model_type: str, model_path: Path) -> None:
            return None

        def load(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
            return DummyAdapter(model_type, model_path, trust_remote_code)

    ep_loader = Mock(spec=EntryPoint)
    ep_loader.name = "loader-model"
    ep_loader.load.return_value = DummyLoader
    mock_adapter_entry_points.return_value.select.return_value = EntryPoints([ep_loader])

    model = PluginModelFactory().create("loader-model", Path("/tmp/path"))
    assert isinstance(model, DummyAdapter)
    assert model.model_type == "loader-model"


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
def test_create_with_duplicate_loader_entrypoints_should_select_matching_loader(mock_adapter_entry_points):
    PluginModelFactory._model_map = None

    class MismatchLoader(AdapterLoaderInterface):
        def __init__(self):
            self._is_match = False

        def precheck(self, model_type: str, model_path: Path) -> None:
            self._is_match = False

        def load(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
            raise AssertionError("mismatched loader should not be selected")

    class MatchLoader(AdapterLoaderInterface):
        def __init__(self):
            self._is_match = False

        def precheck(self, model_type: str, model_path: Path) -> None:
            self._is_match = True

        def load(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
            return DummyAdapter(f"{model_type}-matched", model_path, trust_remote_code)

    eps = EntryPoints(
        [
            make_loader_entry_point("same-model", MismatchLoader),
            make_loader_entry_point("same-model", MatchLoader),
        ]
    )
    mock_adapter_entry_points.return_value.select.return_value = eps

    model = PluginModelFactory().create("same-model", Path("/tmp/path"))

    assert isinstance(model, DummyAdapter)
    assert model.model_type == "same-model-matched"


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
def test_create_with_loader_precheck_version_error_should_try_next_loader(mock_adapter_entry_points):
    PluginModelFactory._model_map = None

    class FailingLoader(AdapterLoaderInterface):
        def precheck(self, model_type: str, model_path: Path) -> None:
            raise VersionError("dependency mismatch")

        def load(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
            raise AssertionError("failing loader should not be selected")

    class MatchLoader(AdapterLoaderInterface):
        def __init__(self):
            self._is_match = False

        def precheck(self, model_type: str, model_path: Path) -> None:
            self._is_match = True

        def load(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
            return DummyAdapter(f"{model_type}-matched", model_path, trust_remote_code)

    eps = EntryPoints(
        [
            make_loader_entry_point("same-model", FailingLoader),
            make_loader_entry_point("same-model", MatchLoader),
        ]
    )
    mock_adapter_entry_points.return_value.select.return_value = eps

    model = PluginModelFactory().create("same-model", Path("/tmp/path"))

    assert isinstance(model, DummyAdapter)
    assert model.model_type == "same-model-matched"


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.DependencyChecker.check_plugin")
@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
def test_create_should_raise_version_error_before_mismatch_loader_fallback(
    mock_adapter_entry_points, mock_check_plugin
):
    PluginModelFactory._model_map = None

    class MismatchLoader(AdapterLoaderInterface):
        def __init__(self):
            self._is_match = False

        def precheck(self, model_type: str, model_path: Path) -> None:
            self._is_match = False

        def load(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
            raise AssertionError("mismatch loader should not hide a dependency error")

    eps = EntryPoints(
        [
            make_loader_entry_point("same-model", MismatchLoader),
            make_entry_point("same-model"),
        ]
    )
    mock_adapter_entry_points.return_value.select.return_value = eps
    mock_check_plugin.side_effect = VersionError("dependency mismatch")

    with pytest.raises(VersionError):
        PluginModelFactory().create("same-model", Path("/tmp/path"))


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
def test_create_with_auto_model_type_should_read_config_json(mock_adapter_entry_points, tmp_path):
    PluginModelFactory._model_map = None

    class DummyLoader(AdapterLoaderInterface):
        def precheck(self, model_type: str, model_path: Path) -> None:
            return None

        def load(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
            return DummyAdapter(model_type, model_path, trust_remote_code)

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe"}),
        encoding="utf-8",
    )
    ep_loader = make_loader_entry_point("qwen3_moe", DummyLoader)
    mock_adapter_entry_points.return_value.select.return_value = EntryPoints([ep_loader])

    model = PluginModelFactory().create(None, tmp_path)

    assert isinstance(model, DummyAdapter)
    assert model.model_type == "qwen3_moe"


@patch("msmodelslim.model.plugin_factory.plugin_model_factory.entry_points")
def test_create_with_unknown_model_type_should_use_config_json_when_supported(mock_adapter_entry_points, tmp_path):
    PluginModelFactory._model_map = None

    class DummyLoader(AdapterLoaderInterface):
        def precheck(self, model_type: str, model_path: Path) -> None:
            return None

        def load(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
            return DummyAdapter(model_type, model_path, trust_remote_code)

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3-moe"}),
        encoding="utf-8",
    )
    ep_loader = make_loader_entry_point("qwen3_moe", DummyLoader)
    mock_adapter_entry_points.return_value.select.return_value = EntryPoints([ep_loader])

    model = PluginModelFactory().create("unknown-model", tmp_path)

    assert isinstance(model, DummyAdapter)
    assert model.model_type == "qwen3_moe"
