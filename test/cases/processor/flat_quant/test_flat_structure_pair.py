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

import torch
import torch.nn as nn

from msmodelslim.processor.flat_quant.flat_quant import FlatQuantProcessorConfig
from msmodelslim.processor.flat_quant.flat_quant_utils.structure_pair import (
    StructurePair,
    NormLinearPair,
    AttnNormLinearPair,
    AttnLinearLinearPair,
    MLPNormLinearPair,
    MLPLinearLinearPair,
)
from msmodelslim.processor.flat_quant.flat_quant_utils.flat_fake_quant_linear import (
    ForwardMode,
    FlatFakeQuantLinear,
    FlatFakeQuantLinearConfig,
)
from msmodelslim.utils.exception import SchemaValidateError


class SimpleTestModel(nn.Module):
    """用于测试的简单模型"""

    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(32)
        self.self_attn = nn.ModuleDict({
            'q_proj': nn.Linear(32, 32),
            'k_proj': nn.Linear(32, 32),
            'v_proj': nn.Linear(32, 32),
            'o_proj': nn.Linear(32, 32),
        })
        self.post_attention_layernorm = nn.LayerNorm(32)
        self.mlp = nn.ModuleDict({
            'gate_proj': nn.Linear(32, 64),
            'up_proj': nn.Linear(32, 64),
            'down_proj': nn.Linear(64, 32),
        })


# ==================== StructurePair 测试 ====================

class TestStructurePair(unittest.TestCase):
    """测试 StructurePair 类 - 结构对管理器基类"""

    def setUp(self):
        """设置测试环境"""
        self.model = SimpleTestModel()
        self.config = FlatQuantProcessorConfig()

    def test_StructurePair_returns_correct_result_when_contain(self):
        """StructurePair-调用contain时-返回正确结果"""
        pair = AttnNormLinearPair(
            config=self.config,
            attn_norm_name="input_layernorm",
            linear_name=["self_attn.q_proj", "self_attn.k_proj"],
            prefix_name="layer.0",
            model=self.model
        )

        self.assertTrue(pair.contain("self_attn.q_proj"))
        self.assertTrue(pair.contain("self_attn.k_proj"))
        self.assertFalse(pair.contain("self_attn.v_proj"))

    def test_StructurePair_has_correct_name_attribute_after_init(self):
        """StructurePair-初始化后-name属性正确"""
        pair = AttnNormLinearPair(
            config=self.config,
            attn_norm_name="input_layernorm",
            linear_name=["self_attn.q_proj"],
            prefix_name="layer.0",
            model=self.model
        )
        self.assertIn("layer.0", pair.name)

    def test_StructurePair_returns_name_when_str_repr(self):
        """StructurePair-调用str或repr时-返回name"""
        pair = AttnNormLinearPair(
            config=self.config,
            attn_norm_name="input_layernorm",
            linear_name=["self_attn.q_proj"],
            prefix_name="layer.0",
            model=self.model
        )
        self.assertEqual(str(pair), pair.name)
        self.assertEqual(repr(pair), pair.name)

    def test_StructurePair_raises_SchemaValidateError_when_sources_not_string(self):
        """StructurePair-初始化时-若sources不是字符串则抛出SchemaValidateError"""
        model = nn.Linear(32, 16)

        with self.assertRaises(SchemaValidateError):
            StructurePair(
                sources=["invalid"],
                targets=["target1"],
                prefix_name="test",
                model=model
            )

    def test_StructurePair_raises_SchemaValidateError_when_targets_not_list(self):
        """StructurePair-初始化时-若targets不是列表则抛出SchemaValidateError"""
        model = nn.Linear(32, 16)

        with self.assertRaises(SchemaValidateError):
            StructurePair(
                sources="valid",
                targets="invalid",
                prefix_name="test",
                model=model
            )

    def test_StructurePair_has_supported_pairs_in_registry(self):
        """StructurePair-检查注册表-包含支持的结构对"""
        self.assertIn(AttnNormLinearPair, StructurePair.support_structure_pairs)
        self.assertIn(AttnLinearLinearPair, StructurePair.support_structure_pairs)
        self.assertIn(MLPNormLinearPair, StructurePair.support_structure_pairs)
        self.assertIn(MLPLinearLinearPair, StructurePair.support_structure_pairs)


# ==================== AttnNormLinearPair 测试 ====================

class TestAttnNormLinearPair(unittest.TestCase):
    """测试 AttnNormLinearPair 类 - 注意力模块中的Norm层与QKV线性层结构对"""

    def setUp(self):
        """设置测试环境"""
        self.model = SimpleTestModel()
        self.config = FlatQuantProcessorConfig()

    def test_AttnNormLinearPair_has_correct_attributes_after_init(self):
        """AttnNormLinearPair-初始化后-属性正确"""
        pair = AttnNormLinearPair(
            config=self.config,
            attn_norm_name="input_layernorm",
            linear_name=["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            prefix_name="layer.0",
            model=self.model
        )
        self.assertEqual(pair.source_modules, "input_layernorm")
        self.assertEqual(len(pair.target_modules), 3)
        self.assertEqual(pair._name, "attn.norm_linear")

    def test_AttnNormLinearPair_returns_correct_result_when_contain(self):
        """AttnNormLinearPair-调用contain时-返回正确结果"""
        pair = AttnNormLinearPair(
            config=self.config,
            attn_norm_name="input_layernorm",
            linear_name=["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            prefix_name="layer.0",
            model=self.model
        )
        self.assertTrue(pair.contain("self_attn.q_proj"))
        self.assertTrue(pair.contain("self_attn.v_proj"))
        self.assertFalse(pair.contain("self_attn.o_proj"))

    def test_AttnNormLinearPair_has_correct_name_attribute(self):
        """AttnNormLinearPair-检查-name属性正确"""
        self.assertTrue(hasattr(AttnNormLinearPair, '_name'))
        self.assertEqual(AttnNormLinearPair._name, "attn.norm_linear")


# ==================== AttnLinearLinearPair 测试 ====================

class TestAttnLinearLinearPair(unittest.TestCase):
    """测试 AttnLinearLinearPair 类 - 注意力模块中前一个Linear与后一个Linear之间的结构对"""

    def setUp(self):
        """设置测试环境"""
        self.model = SimpleTestModel()
        self.config = FlatQuantProcessorConfig()

    def test_AttnLinearLinearPair_has_correct_attributes_after_init(self):
        """AttnLinearLinearPair-初始化后-属性正确"""
        pair = AttnLinearLinearPair(
            config=self.config,
            pre_linear_name="self_attn.v_proj",
            post_linear_name=["self_attn.o_proj"],
            prefix_name="layer.0",
            model=self.model,
            head_dim=8,
            num_attention_heads=4
        )
        self.assertEqual(pair.source_modules, "self_attn.v_proj")
        self.assertEqual(pair.target_modules, ["self_attn.o_proj"])
        self.assertEqual(pair.head_dim, 8)
        self.assertEqual(pair.num_attention_heads, 4)
        self.assertEqual(pair._name, "attn.linear_linear")

    def test_AttnLinearLinearPair_head_dim_is_none_after_init_without_head_dim(self):
        """AttnLinearLinearPair-初始化时-若缺少head_dim则head_dim为None"""
        pair = AttnLinearLinearPair(
            config=self.config,
            pre_linear_name="self_attn.v_proj",
            post_linear_name=["self_attn.o_proj"],
            prefix_name="layer.0",
            model=self.model
        )
        self.assertIsNone(pair.head_dim)
        self.assertIsNone(pair.num_attention_heads)


# ==================== MLPNormLinearPair 测试 ====================

class TestMLPNormLinearPair(unittest.TestCase):
    """测试 MLPNormLinearPair 类 - MLP模块中Norm层与Gate-Up线性层的结构对"""

    def setUp(self):
        """设置测试环境"""
        self.model = SimpleTestModel()
        self.config = FlatQuantProcessorConfig()

    def test_MLPNormLinearPair_has_correct_attributes_after_init(self):
        """MLPNormLinearPair-初始化后-属性正确"""
        pair = MLPNormLinearPair(
            config=self.config,
            mlp_norm_name="post_attention_layernorm",
            linear_name=["mlp.gate_proj", "mlp.up_proj"],
            prefix_name="layer.0",
            model=self.model
        )
        self.assertEqual(pair.source_modules, "post_attention_layernorm")
        self.assertEqual(len(pair.target_modules), 2)
        self.assertEqual(pair._name, "mlp.norm_linear")

    def test_MLPNormLinearPair_has_correct_name_attribute(self):
        """MLPNormLinearPair-检查-name属性正确"""
        self.assertTrue(hasattr(MLPNormLinearPair, '_name'))
        self.assertEqual(MLPNormLinearPair._name, "mlp.norm_linear")


# ==================== MLPLinearLinearPair 测试 ====================

class TestMLPLinearLinearPair(unittest.TestCase):
    """测试 MLPLinearLinearPair 类 - MLP模块中前一个Linear与后一个Linear之间的结构对"""

    def setUp(self):
        """设置测试环境"""
        self.model = SimpleTestModel()
        self.config = FlatQuantProcessorConfig()

    def test_MLPLinearLinearPair_has_correct_attributes_after_init(self):
        """MLPLinearLinearPair-初始化后-属性正确"""
        pair = MLPLinearLinearPair(
            config=self.config,
            pre_linear_name="mlp.up_proj",
            post_linear_name=["mlp.down_proj"],
            prefix_name="layer.0",
            model=self.model
        )
        self.assertEqual(pair.source_modules, "mlp.up_proj")
        self.assertEqual(pair.target_modules, ["mlp.down_proj"])
        self.assertEqual(pair._name, "mlp.linear_linear")


if __name__ == '__main__':
    unittest.main()
