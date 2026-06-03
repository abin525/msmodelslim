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
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import torch  # noqa: F401
except ModuleNotFoundError as e:
    raise unittest.SkipTest("torch is not installed; skip qwen3_5_moe loader unit tests") from e

from msmodelslim.model.qwen3_5_moe.loader import Qwen3_5MoeAdapterLoader
from msmodelslim.utils.exception import VersionError


def _setup_transformers_mocks():
    if "transformers" not in sys.modules:
        try:
            import transformers  # noqa: F401
        except ImportError:
            sys.modules["transformers"] = types.ModuleType("transformers")
    transformers_mod = sys.modules["transformers"]
    for attr in ("Qwen3_5MoeForConditionalGeneration", "Qwen3_5ForConditionalGeneration", "AutoProcessor"):
        if not hasattr(transformers_mod, attr):
            setattr(transformers_mod, attr, MagicMock(name=attr))
    if "transformers.masking_utils" not in sys.modules:
        masking_utils = types.ModuleType("transformers.masking_utils")
        masking_utils.create_causal_mask = MagicMock()
        sys.modules["transformers.masking_utils"] = masking_utils


_setup_transformers_mocks()

try:
    from msmodelslim.model.qwen3_5_moe.model_adapter import Qwen3_5ModelAdapter

    _QWEN35_MOE_IMPORT_OK = True
except Exception:
    Qwen3_5ModelAdapter = None
    _QWEN35_MOE_IMPORT_OK = False


def _mock_adapter_init(self, model_type, model_path, trust_remote_code=False):
    self.model_type = model_type
    self.model_path = model_path
    self.trust_remote_code = trust_remote_code
    self._processor = None
    self._tokenizer = None


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5MoeAdapterLoaderAdapterClassPath(unittest.TestCase):
    """测试Qwen3_5MoeAdapterLoader的ADAPTER_CLASS_PATH配置"""

    def test_adapter_class_path_when_defined_then_point_to_qwen3_5_model_adapter(self):
        """正常：ADAPTER_CLASS_PATH应指向Qwen3_5ModelAdapter"""
        self.assertEqual(
            Qwen3_5MoeAdapterLoader.ADAPTER_CLASS_PATH,
            "msmodelslim.model.qwen3_5_moe.model_adapter:Qwen3_5ModelAdapter",
        )


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5MoeAdapterLoaderLoad(unittest.TestCase):
    """测试Qwen3_5MoeAdapterLoader的load方法"""

    def setUp(self):
        self.loader = Qwen3_5MoeAdapterLoader()
        self.model_type = "Qwen3.5-MoE-A3B"
        self.model_path = Path("/tmp/qwen3_5_moe")

    def test_load_with_valid_params_when_called_then_return_qwen3_5_model_adapter(self):
        """正常：load应实例化并返回Qwen3_5ModelAdapter"""
        with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.set_plugin"):
            with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.check_plugin"):
                with patch("msmodelslim.model.plugin_factory.base_loader.get_require_packages", return_value={}):
                    with patch("msmodelslim.model.plugin_factory.base_loader.import_module") as mock_import:
                        mock_import.return_value = SimpleNamespace(Qwen3_5ModelAdapter=Qwen3_5ModelAdapter)
                        with patch(
                            "msmodelslim.model.common.vlm_base.VLMBaseModelAdapter.__init__", _mock_adapter_init
                        ):
                            adapter = self.loader.load(
                                model_type=self.model_type,
                                model_path=self.model_path,
                                trust_remote_code=True,
                            )

        self.assertIsInstance(adapter, Qwen3_5ModelAdapter)
        self.assertTrue(adapter.trust_remote_code)

    def test_load_with_trust_remote_code_false_when_called_then_pass_false(self):
        """边界：trust_remote_code默认False时应传递False"""
        with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.set_plugin"):
            with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.check_plugin"):
                with patch("msmodelslim.model.plugin_factory.base_loader.get_require_packages", return_value={}):
                    with patch("msmodelslim.model.plugin_factory.base_loader.import_module") as mock_import:
                        mock_import.return_value = SimpleNamespace(Qwen3_5ModelAdapter=Qwen3_5ModelAdapter)
                        with patch(
                            "msmodelslim.model.common.vlm_base.VLMBaseModelAdapter.__init__", _mock_adapter_init
                        ):
                            adapter = self.loader.load(
                                model_type=self.model_type,
                                model_path=self.model_path,
                            )

        self.assertFalse(adapter.trust_remote_code)


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5MoeAdapterLoaderPrecheck(unittest.TestCase):
    """测试Qwen3_5MoeAdapterLoader的precheck方法"""

    def setUp(self):
        self.loader = Qwen3_5MoeAdapterLoader()
        self.model_type = "Qwen3.5-MoE-A3B"
        self.model_path = Path("/tmp/qwen3_5_moe")

    def test_precheck_with_valid_model_type_when_called_then_check_dependencies(self):
        """正常：precheck应触发依赖检查"""
        with patch(
            "msmodelslim.model.plugin_factory.base_loader.msmodelslim_config",
            SimpleNamespace(model_adapter_dependencies={}),
        ):
            with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.set_plugin") as mock_set:
                with patch("msmodelslim.model.plugin_factory.base_loader.DependencyChecker.check_plugin"):
                    self.loader.precheck(model_type=self.model_type, model_path=self.model_path)

        plugin_name = mock_set.call_args[0][0]
        self.assertEqual(plugin_name, f"msmodelslim.model_adapter.plugins:{self.model_type}")

    def test_precheck_when_dependency_check_fails_then_raise_version_error(self):
        """异常：依赖检查失败时应抛出VersionError"""
        with patch(
            "msmodelslim.model.plugin_factory.base_loader.msmodelslim_config",
            SimpleNamespace(model_adapter_dependencies={}),
        ):
            with patch(
                "msmodelslim.model.plugin_factory.base_loader.DependencyChecker.check_plugin",
                side_effect=VersionError("dependency mismatch"),
            ):
                with self.assertRaises(VersionError) as context:
                    self.loader.precheck(model_type=self.model_type, model_path=self.model_path)

                self.assertIn("Dependency check failed for plugin", str(context.exception))
