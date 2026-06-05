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

import os
import json
import tempfile
import unittest
from unittest.mock import MagicMock

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import QuantType
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.save.writer.json_description import JsonDescriptionWriter


class TestJsonDescriptionWriterInit(unittest.TestCase):
    """JsonDescriptionWriter初始化测试类"""

    def test_init_given_valid_params_when_constructed_then_creates_writer(self):
        """测试有效参数构造"""
        logger = MagicMock()
        writer = JsonDescriptionWriter(
            logger=logger,
            model_quant_type=QuantType.W8A8,
        )
        self.assertIsNotNone(writer)
        self.assertFalse(writer.is_closed)

    def test_init_given_custom_json_name_when_constructed_then_stores_name(self):
        """测试自定义json_name"""
        logger = MagicMock()
        writer = JsonDescriptionWriter(
            logger=logger,
            model_quant_type=QuantType.W8A8,
            json_name="custom.json",
        )
        self.assertEqual(writer.json_name, "custom.json")


class TestJsonDescriptionWriterWrite(unittest.TestCase):
    """JsonDescriptionWriter.write方法测试类"""

    def test_write_given_valid_kv_when_called_then_writes_to_json(self):
        """测试写入有效键值对"""
        logger = MagicMock()
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = JsonDescriptionWriter(
                logger=logger,
                model_quant_type=QuantType.W8A8,
                json_name="test.json",
                save_directory=tmpdir,
            )
            # write方法接受QuantType枚举值
            writer["layer.weight"] = QuantType.W8A8
            writer["layer.bias"] = QuantType.FLOAT
            writer.close()

            json_path = os.path.join(tmpdir, "test.json")
            self.assertTrue(os.path.exists(json_path))
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertEqual(data["layer.weight"], "W8A8")
            self.assertEqual(data["layer.bias"], "FLOAT")

    def test_write_given_closed_writer_when_called_then_does_not_write(self):
        """测试关闭后写入不生效"""
        logger = MagicMock()
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = JsonDescriptionWriter(
                logger=logger,
                model_quant_type=QuantType.W8A8,
                json_name="test.json",
                save_directory=tmpdir,
            )
            writer.close()
            writer["layer.weight"] = QuantType.W8A8  # 应该被忽略

            json_path = os.path.join(tmpdir, "test.json")
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertNotIn("layer.weight", data)


class TestJsonDescriptionWriterClose(unittest.TestCase):
    """JsonDescriptionWriter.close方法测试类"""

    def test_close_when_called_then_marks_as_closed(self):
        """测试关闭标记"""
        logger = MagicMock()
        writer = JsonDescriptionWriter(
            logger=logger,
            model_quant_type=QuantType.W8A8,
            json_name="test.json",
        )
        writer.close()
        self.assertTrue(writer.is_closed)

    def test_close_when_called_then_creates_json_file(self):
        """测试关闭时创建JSON文件"""
        logger = MagicMock()
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = JsonDescriptionWriter(
                logger=logger,
                model_quant_type=QuantType.W8A8,
                json_name="test.json",
                save_directory=tmpdir,
            )
            writer["test_key"] = QuantType.W8A8
            writer.close()

            json_path = os.path.join(tmpdir, "test.json")
            self.assertTrue(os.path.exists(json_path))

    def test_close_given_kvcache_quant_when_called_then_includes_kv_type(self):
        """测试KV cache量化写入json"""
        logger = MagicMock()
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = JsonDescriptionWriter(
                logger=logger,
                model_quant_type=QuantType.W8A8,
                use_kvcache_quant=True,
                json_name="test.json",
                save_directory=tmpdir,
            )
            writer.close()

            json_path = os.path.join(tmpdir, "test.json")
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertIn("kv_cache_type", data)

    def test_close_given_fa_quant_when_called_then_includes_fa_type(self):
        """测试FA量化写入json"""
        logger = MagicMock()
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = JsonDescriptionWriter(
                logger=logger,
                model_quant_type=QuantType.W8A8,
                use_fa_quant=True,
                json_name="test.json",
                save_directory=tmpdir,
            )
            writer.close()

            json_path = os.path.join(tmpdir, "test.json")
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertIn("fa_quant_type", data)


if __name__ == '__main__':
    unittest.main()
