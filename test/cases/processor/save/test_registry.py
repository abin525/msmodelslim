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

import unittest
from unittest.mock import MagicMock, patch
from typing import Literal

from pydantic import BaseModel

from msmodelslim.processor.save.registry import (  # pylint: disable=no-name-in-module
    register_quant_format,
    create_quant_format,
    parse_save_config,
    _REGISTRY,
)
from msmodelslim.format.base import QuantFormatConfig


class TestRegisterQuantFormat(unittest.TestCase):
    """测试 register_quant_format 函数"""

    def setUp(self):
        """测试前保存并清空注册表"""
        self._original_registry = _REGISTRY.copy()
        _REGISTRY.clear()

    def tearDown(self):
        """测试后恢复注册表"""
        _REGISTRY.clear()
        _REGISTRY.update(self._original_registry)

    def test_should_register_config_and_format_class(self):
        """测试注册配置类和格式类"""

        class TestConfig(QuantFormatConfig):
            type: Literal["test"] = "test"

        class TestFormat:
            pass

        register_quant_format(TestConfig, TestFormat)
        self.assertIn(TestConfig, _REGISTRY)
        self.assertEqual(_REGISTRY[TestConfig], TestFormat)

    def test_should_overwrite_existing_registration(self):
        """测试覆盖已有注册"""

        class TestConfig(QuantFormatConfig):
            type: Literal["test"] = "test"

        class TestFormat1:
            pass

        class TestFormat2:
            pass

        register_quant_format(TestConfig, TestFormat1)
        register_quant_format(TestConfig, TestFormat2)
        self.assertEqual(_REGISTRY[TestConfig], TestFormat2)


class TestCreateQuantFormat(unittest.TestCase):
    """测试 create_quant_format 函数"""

    def setUp(self):
        """测试前保存并清空注册表"""
        self._original_registry = _REGISTRY.copy()
        _REGISTRY.clear()

    def tearDown(self):
        """测试后恢复注册表"""
        _REGISTRY.clear()
        _REGISTRY.update(self._original_registry)

    @patch('msmodelslim.processor.save.registry._ensure_builtin_quant_formats_registered')
    def test_should_raise_for_unregistered_config_type(self, mock_ensure):
        """测试未注册的配置类型抛出异常"""

        class TestConfig(QuantFormatConfig):
            type: Literal["test"] = "test"

        mock_config = MagicMock()
        mock_config.format = TestConfig()

        with self.assertRaises(TypeError) as cm:
            create_quant_format(mock_config, MagicMock())
        self.assertIn("No quant save format registered", str(cm.exception))

    @patch('msmodelslim.processor.save.registry._ensure_builtin_quant_formats_registered')
    def test_should_create_format_for_registered_config(self, mock_ensure):
        """测试为已注册的配置创建格式实例"""

        class TestConfig(QuantFormatConfig):
            type: Literal["test"] = "test"

        class TestFormat:
            def __init__(self, config, ctx, json_writer, safetensors_writer):
                self.config = config
                self.ctx = ctx

        register_quant_format(TestConfig, TestFormat)

        mock_config = MagicMock()
        test_config_instance = TestConfig()
        mock_config.format = test_config_instance

        mock_ctx = MagicMock()
        result = create_quant_format(mock_config, mock_ctx)
        self.assertIsInstance(result, TestFormat)
        self.assertEqual(result.config, test_config_instance)

    @patch('msmodelslim.processor.save.registry._ensure_builtin_quant_formats_registered')
    def test_should_use_default_writers_when_not_provided(self, mock_ensure):
        """测试未提供 writer 时使用默认值"""

        class TestConfig(QuantFormatConfig):
            type: Literal["test"] = "test"

        class TestFormat:
            def __init__(self, config, ctx, json_writer, safetensors_writer):
                self.json_writer = json_writer
                self.safetensors_writer = safetensors_writer

        register_quant_format(TestConfig, TestFormat)

        mock_config = MagicMock()
        mock_config.format = TestConfig()

        result = create_quant_format(mock_config, MagicMock())
        self.assertIsNotNone(result.json_writer)
        self.assertIsNotNone(result.safetensors_writer)


class TestParseSaveConfig(unittest.TestCase):
    """测试 parse_save_config 函数"""

    def setUp(self):
        """测试前保存并清空注册表"""
        self._original_registry = _REGISTRY.copy()
        _REGISTRY.clear()

    def tearDown(self):
        """测试后恢复注册表"""
        _REGISTRY.clear()
        _REGISTRY.update(self._original_registry)

    @patch('msmodelslim.processor.save.registry._ensure_builtin_quant_formats_registered')
    def test_should_raise_for_unregistered_type(self, mock_ensure):
        """测试未注册的 type 抛出异常"""
        with self.assertRaises(TypeError) as cm:
            parse_save_config({"type": "nonexistent"})
        self.assertIn("No quant save config parser registered", str(cm.exception))


class TestParseSaveConfigExtended(unittest.TestCase):
    """测试 parse_save_config 扩展用例"""

    def setUp(self):
        """测试前保存并清空注册表"""
        self._original_registry = _REGISTRY.copy()
        _REGISTRY.clear()

    def tearDown(self):
        """测试后恢复注册表"""
        _REGISTRY.clear()
        _REGISTRY.update(self._original_registry)

    @patch('msmodelslim.processor.save.registry._ensure_builtin_quant_formats_registered')
    def test_should_find_matching_config_by_type(self, mock_ensure):
        """测试通过 type 字段找到匹配的配置"""

        class TestConfig(QuantFormatConfig):
            type: Literal["test_format"] = "test_format"

        register_quant_format(TestConfig, MagicMock())

        result = parse_save_config({"type": "test_format"})
        self.assertIsInstance(result, TestConfig)

    @patch('msmodelslim.processor.save.registry._ensure_builtin_quant_formats_registered')
    def test_should_skip_config_without_type_field(self, mock_ensure):
        """测试跳过没有 type 字段的配置"""

        class NoTypeConfig(BaseModel):
            name: str = "test"

        register_quant_format(NoTypeConfig, MagicMock())

        with self.assertRaises(TypeError):
            parse_save_config({"type": "test"})


class TestCreateQuantFormatExtended(unittest.TestCase):
    """测试 create_quant_format 扩展用例"""

    def setUp(self):
        """测试前保存并清空注册表"""
        self._original_registry = _REGISTRY.copy()
        _REGISTRY.clear()

    def tearDown(self):
        """测试后恢复注册表"""
        _REGISTRY.clear()
        _REGISTRY.update(self._original_registry)

    @patch('msmodelslim.processor.save.registry._ensure_builtin_quant_formats_registered')
    def test_should_use_provided_writers(self, mock_ensure):
        """测试使用提供的 writer"""

        class TestConfig(QuantFormatConfig):
            type: Literal["test"] = "test"

        class TestFormat:
            def __init__(self, config, ctx, json_writer, safetensors_writer):
                self.json_writer = json_writer
                self.safetensors_writer = safetensors_writer

        register_quant_format(TestConfig, TestFormat)

        mock_config = MagicMock()
        mock_config.format = TestConfig()

        mock_json_writer = MagicMock()
        mock_safetensors_writer = MagicMock()

        result = create_quant_format(mock_config, MagicMock(), mock_json_writer, mock_safetensors_writer)
        self.assertEqual(result.json_writer, mock_json_writer)
        self.assertEqual(result.safetensors_writer, mock_safetensors_writer)


if __name__ == '__main__':
    unittest.main()
