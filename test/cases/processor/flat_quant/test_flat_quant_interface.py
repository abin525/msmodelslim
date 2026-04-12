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
from abc import ABC

from msmodelslim.processor.flat_quant.flat_quant_interface import FlatQuantInterface


class TestFlatQuantInterface(unittest.TestCase):
    """测试 FlatQuantInterface 接口类"""

    def test_has_abstract_method(self):
        """测试包含抽象方法 get_flatquant_subgraph"""
        self.assertTrue(hasattr(FlatQuantInterface, 'get_flatquant_subgraph'))

    def test_is_interface_class(self):
        """测试 FlatQuantInterface 是接口类"""
        # FlatQuantInterface 是一个接口类，可以被继承
        self.assertTrue(callable(FlatQuantInterface.get_flatquant_subgraph))


class MockFlatQuantAdapter(FlatQuantInterface):
    """用于测试的 FlatQuantInterface 模拟实现"""

    def get_flatquant_subgraph(self):
        """返回模拟的结构配置"""
        from msmodelslim.processor.flat_quant.flat_quant_utils.structure_pair import (
            AttnNormLinearPair,
            AttnLinearLinearPair,
            MLPNormLinearPair,
            MLPLinearLinearPair
        )

        structure_configs = [
            {
                "source": "input_layernorm",
                "targets": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                "pair_class": AttnNormLinearPair
            },
            {
                "source": "self_attn.v_proj",
                "targets": ["self_attn.o_proj"],
                "pair_class": AttnLinearLinearPair,
                "extra_config": {
                    'head_dim': 64,
                    'num_attention_heads': 8
                }
            },
            {
                "source": "post_attention_layernorm",
                "targets": ["mlp.gate_proj", "mlp.up_proj"],
                "pair_class": MLPNormLinearPair
            },
            {
                "source": "mlp.up_proj",
                "targets": ["mlp.down_proj"],
                "pair_class": MLPLinearLinearPair
            }
        ]
        return structure_configs


class TestMockFlatQuantAdapter(unittest.TestCase):
    """测试模拟适配器实现"""

    def setUp(self):
        """设置测试环境"""
        self.adapter = MockFlatQuantAdapter()

    def test_get_flatquant_subgraph(self):
        """测试 get_flatquant_subgraph 方法"""
        structure_configs = self.adapter.get_flatquant_subgraph()
        self.assertIsInstance(structure_configs, list)
        self.assertEqual(len(structure_configs), 4)

    def test_structure_config_format(self):
        """测试结构配置格式"""
        structure_configs = self.adapter.get_flatquant_subgraph()

        for config in structure_configs:
            self.assertIn("source", config)
            self.assertIn("targets", config)
            self.assertIn("pair_class", config)
            self.assertIsInstance(config["source"], str)
            self.assertIsInstance(config["targets"], list)


if __name__ == '__main__':
    unittest.main()
