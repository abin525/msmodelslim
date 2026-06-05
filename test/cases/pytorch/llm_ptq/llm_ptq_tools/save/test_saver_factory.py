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

import tempfile
import unittest
from unittest.mock import MagicMock

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.save.saver.factory import SaverFactory
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.save.saver.multi import MultiSaver


class TestSaverFactoryCreate(unittest.TestCase):
    """SaverFactory.create方法测试类"""

    def _make_cfg(self):
        from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import QuantType

        cfg = MagicMock()
        cfg.model_quant_type = QuantType.W8A8
        cfg.use_kvcache_quant = False
        cfg.use_fa_quant = False
        cfg.pdmix = False
        return cfg

    def test_create_given_safe_tensor_type_when_called_then_returns_safetensors_saver(self):
        """测试safe_tensor类型返回SafetensorsSaver"""
        cfg = self._make_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            saver = SaverFactory.create(
                "safe_tensor",
                output_dir=tmpdir,
                cfg=cfg,
                safetensors_name="model.safetensors",
                json_name="config.json",
                part_file_size=None,
            )
            self.assertIsNotNone(saver)

    def test_create_given_numpy_type_when_called_then_returns_npy_saver(self):
        """测试numpy类型返回NpySaver"""
        saver = SaverFactory.create("numpy", output_dir="/tmp/test")
        self.assertIsNotNone(saver)

    def test_create_given_ascendV1_type_when_called_then_returns_ascend_v1_saver(self):
        """测试ascendV1类型返回AscendV1Saver"""
        cfg = self._make_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            saver = SaverFactory.create(
                "ascendV1",
                output_dir=tmpdir,
                cfg=cfg,
                safetensors_name="model.safetensors",
                json_name="config.json",
                part_file_size=None,
                group_size=0,
                enable_communication_quant=False,
            )
            self.assertIsNotNone(saver)

    def test_create_given_invalid_string_type_when_called_then_raises_value_error(self):
        """测试无效字符串类型抛出ValueError"""
        with self.assertRaises(ValueError):
            SaverFactory.create("invalid_type")

    def test_create_given_invalid_type_when_called_then_raises_type_error(self):
        """测试无效类型抛出TypeError"""
        with self.assertRaises(TypeError):
            SaverFactory.create(123)

    def test_create_given_list_with_single_type_when_called_then_returns_single_saver(self):
        """测试单元素列表返回单个saver"""
        saver = SaverFactory.create(["numpy"], output_dir="/tmp/test")
        self.assertIsNotNone(saver)

    def test_create_given_list_with_multiple_types_when_called_then_returns_multi_saver(self):
        """测试多元素列表返回MultiSaver"""
        cfg = self._make_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            saver = SaverFactory.create(
                ["numpy", "safe_tensor"],
                output_dir=tmpdir,
                cfg=cfg,
                safetensors_name="model.safetensors",
                json_name="config.json",
                part_file_size=None,
            )
            self.assertIsInstance(saver, MultiSaver)


class TestSaverFactoryCreateMultiSaver(unittest.TestCase):
    """SaverFactory.create_multi_saver方法测试类"""

    def test_create_multi_saver_given_multiple_types_when_called_then_registers_all(self):
        """测试创建多saver注册所有类型"""
        from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import QuantType

        cfg = MagicMock()
        cfg.model_quant_type = QuantType.W8A8
        cfg.use_kvcache_quant = False
        cfg.use_fa_quant = False
        with tempfile.TemporaryDirectory() as tmpdir:
            saver = SaverFactory.create_multi_saver(
                ["numpy"],
                output_dir=tmpdir,
                cfg=cfg,
                safetensors_name="model.safetensors",
                json_name="config.json",
                part_file_size=None,
            )
            self.assertIsInstance(saver, MultiSaver)


if __name__ == '__main__':
    unittest.main()
