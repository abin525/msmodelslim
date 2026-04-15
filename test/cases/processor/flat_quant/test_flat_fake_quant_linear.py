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
from unittest.mock import MagicMock

import torch
import torch.nn as nn

from msmodelslim.processor.flat_quant.flat_quant_utils.flat_fake_quant_linear import (
    ForwardMode,
    FlatFakeQuantLinear,
    FlatFakeQuantLinearConfig,
    FlatNormWrapper,
)


# ==================== ForwardMode 测试 ====================

class TestForwardMode(unittest.TestCase):
    """测试 ForwardMode 类 - 前向传播模式枚举"""

    def test_ForwardMode_has_correct_constants(self):
        """ForwardMode-检查-模式常量正确"""
        self.assertEqual(ForwardMode.ORG, "org")
        self.assertEqual(ForwardMode.CALIB, "calib")
        self.assertEqual(ForwardMode.EVAL, "eval")

    def test_ForwardMode_returns_correct_description_when_get_description(self):
        """ForwardMode-调用get_description时-返回正确描述"""
        self.assertEqual(ForwardMode.get_description("org"), "原生模式")
        self.assertEqual(ForwardMode.get_description("calib"), "校准模式")
        self.assertEqual(ForwardMode.get_description("eval"), "推理模式")
        self.assertEqual(ForwardMode.get_description("unknown"), "未知模式")


# ==================== FlatFakeQuantLinearConfig 测试 ====================

class TestFlatFakeQuantLinearConfig(unittest.TestCase):
    """测试 FlatFakeQuantLinearConfig 类 - 伪量化线性层配置"""

    def test_FlatFakeQuantLinearConfig_w_bits_is_16_after_init_with_defaults(self):
        """FlatFakeQuantLinearConfig-初始化后默认-w_bits为16"""
        config = FlatFakeQuantLinearConfig()
        self.assertEqual(config.w_bits, 16)

    def test_FlatFakeQuantLinearConfig_a_bits_is_16_after_init_with_defaults(self):
        """FlatFakeQuantLinearConfig-初始化后默认-a_bits为16"""
        config = FlatFakeQuantLinearConfig()
        self.assertEqual(config.a_bits, 16)

    def test_FlatFakeQuantLinearConfig_w_asym_is_false_after_init_with_defaults(self):
        """FlatFakeQuantLinearConfig-初始化后默认-w_asym为False"""
        config = FlatFakeQuantLinearConfig()
        self.assertFalse(config.w_asym)

    def test_FlatFakeQuantLinearConfig_a_asym_is_false_after_init_with_defaults(self):
        """FlatFakeQuantLinearConfig-初始化后默认-a_asym为False"""
        config = FlatFakeQuantLinearConfig()
        self.assertFalse(config.a_asym)

    def test_FlatFakeQuantLinearConfig_lwc_is_false_after_init_with_defaults(self):
        """FlatFakeQuantLinearConfig-初始化后默认-lwc为False"""
        config = FlatFakeQuantLinearConfig()
        self.assertFalse(config.lwc)

    def test_FlatFakeQuantLinearConfig_lac_is_false_after_init_with_defaults(self):
        """FlatFakeQuantLinearConfig-初始化后默认-lac为False"""
        config = FlatFakeQuantLinearConfig()
        self.assertFalse(config.lac)

    def test_FlatFakeQuantLinearConfig_a_groupsize_is_minus_1_after_init_with_defaults(self):
        """FlatFakeQuantLinearConfig-初始化后默认-a_groupsize为-1"""
        config = FlatFakeQuantLinearConfig()
        self.assertEqual(config.a_groupsize, -1)

    def test_FlatFakeQuantLinearConfig_a_per_tensor_is_false_after_init_with_defaults(self):
        """FlatFakeQuantLinearConfig-初始化后默认-a_per_tensor为False"""
        config = FlatFakeQuantLinearConfig()
        self.assertFalse(config.a_per_tensor)

    def test_FlatFakeQuantLinearConfig_has_custom_values_after_init_with_custom(self):
        """FlatFakeQuantLinearConfig-初始化后自定义-属性值与输入一致"""
        config = FlatFakeQuantLinearConfig(
            w_bits=4,
            a_bits=8,
            w_asym=True,
            a_asym=False,
            lwc=True,
            lac=True,
            a_groupsize=128,
            a_per_tensor=True
        )
        self.assertEqual(config.w_bits, 4)
        self.assertEqual(config.a_bits, 8)
        self.assertTrue(config.w_asym)
        self.assertFalse(config.a_asym)
        self.assertTrue(config.lwc)
        self.assertTrue(config.lac)
        self.assertEqual(config.a_groupsize, 128)
        self.assertTrue(config.a_per_tensor)


# ==================== FlatFakeQuantLinear 测试 ====================

class TestFlatFakeQuantLinear(unittest.TestCase):
    """测试 FlatFakeQuantLinear 类 - 支持变换矩阵的伪量化线性层"""

    def setUp(self):
        """设置测试环境"""
        self.linear = nn.Linear(32, 16)
        self.config = FlatFakeQuantLinearConfig()

    def test_FlatFakeQuantLinear_has_correct_attributes_after_init(self):
        """FlatFakeQuantLinear-初始化后-属性正确"""
        flat_linear = FlatFakeQuantLinear(self.config, self.linear)
        self.assertIs(flat_linear.linear, self.linear)
        self.assertEqual(flat_linear._mode, ForwardMode.ORG)

    def test_FlatFakeQuantLinear_weight_equals_linear_weight_after_init(self):
        """FlatFakeQuantLinear-初始化后-weight属性与linear.weight一致"""
        flat_linear = FlatFakeQuantLinear(self.config, self.linear)
        self.assertTrue(torch.equal(flat_linear.weight, self.linear.weight))

    def test_FlatFakeQuantLinear_bias_equals_linear_bias_after_init(self):
        """FlatFakeQuantLinear-初始化后-bias属性与linear.bias一致"""
        flat_linear = FlatFakeQuantLinear(self.config, self.linear)
        if self.linear.bias is not None:
            self.assertTrue(torch.equal(flat_linear.bias, self.linear.bias))
        else:
            self.assertIsNone(flat_linear.bias)

    def test_FlatFakeQuantLinear_output_equals_linear_output_when_forward_org_mode(self):
        """FlatFakeQuantLinear-ORG模式forward时-输出与linear一致"""
        flat_linear = FlatFakeQuantLinear(self.config, self.linear)
        x = torch.randn(2, 32)
        output = flat_linear(x)
        expected = self.linear(x)
        self.assertEqual(output.shape, expected.shape)
        self.assertTrue(torch.allclose(output, expected))

    def test_FlatFakeQuantLinear_mode_is_eval_when_change_mode_to_eval(self):
        """FlatFakeQuantLinear-调用change_mode(EVAL)后-mode为EVAL"""
        flat_linear = FlatFakeQuantLinear(self.config, self.linear)
        flat_linear.change_mode(ForwardMode.EVAL)
        self.assertEqual(flat_linear._mode, ForwardMode.EVAL)

    def test_FlatFakeQuantLinear_mode_is_calib_when_change_mode_to_calib(self):
        """FlatFakeQuantLinear-调用change_mode(CALIB)后-mode为CALIB"""
        flat_linear = FlatFakeQuantLinear(self.config, self.linear)
        flat_linear.change_mode(ForwardMode.CALIB)
        self.assertEqual(flat_linear._mode, ForwardMode.CALIB)

    def test_FlatFakeQuantLinear_sets_trans_correctly_when_set_trans(self):
        """FlatFakeQuantLinear-调用set_trans后-变换矩阵正确设置"""
        flat_linear = FlatFakeQuantLinear(self.config, self.linear)
        weight_in_trans = MagicMock()
        weight_out_trans = MagicMock()
        act_in_trans = MagicMock()
        save_trans = MagicMock()

        flat_linear.set_trans(
            weight_in_trans=weight_in_trans,
            weight_out_trans=weight_out_trans,
            act_in_trans=act_in_trans,
            save_trans=save_trans
        )

        self.assertIs(flat_linear.weight_in_trans, weight_in_trans)
        self.assertIs(flat_linear.weight_out_trans, weight_out_trans)
        self.assertIs(flat_linear.act_in_trans, act_in_trans)
        self.assertIs(flat_linear.save_trans, save_trans)

    def test_FlatFakeQuantLinear_returns_linear_when_unwrapper(self):
        """FlatFakeQuantLinear-调用unwrapper后-返回原始linear"""
        flat_linear = FlatFakeQuantLinear(self.config, self.linear)
        unwrapped = flat_linear.unwrapper()
        self.assertIs(unwrapped, self.linear)

    def test_FlatFakeQuantLinear_contains_weight_shape_when_extra_repr(self):
        """FlatFakeQuantLinear-调用extra_repr后-包含weight shape"""
        flat_linear = FlatFakeQuantLinear(self.config, self.linear)
        repr_str = flat_linear.extra_repr()
        self.assertIn("weight shape", repr_str)


# ==================== FlatNormWrapper 测试 ====================

class TestFlatNormWrapper(unittest.TestCase):
    """测试 FlatNormWrapper 类 - 支持变换矩阵的归一化层包装器"""

    def setUp(self):
        """设置测试环境"""
        self.norm = nn.LayerNorm(32)

    def test_FlatNormWrapper_has_correct_attributes_after_init(self):
        """FlatNormWrapper-初始化后-属性正确"""
        wrapper = FlatNormWrapper(self.norm)
        self.assertIs(wrapper.norm, self.norm)
        self.assertIsNone(wrapper.trans)
        self.assertEqual(wrapper._mode, ForwardMode.ORG)

    def test_FlatNormWrapper_has_trans_after_init_with_trans(self):
        """FlatNormWrapper-初始化带trans后-trans属性正确"""
        trans = MagicMock()
        wrapper = FlatNormWrapper(self.norm, trans)
        self.assertIs(wrapper.trans, trans)

    def test_FlatNormWrapper_output_equals_norm_output_when_forward_org_mode(self):
        """FlatNormWrapper-ORG模式forward时-输出与norm一致"""
        wrapper = FlatNormWrapper(self.norm)
        x = torch.randn(2, 32)
        output = wrapper(x)
        expected = self.norm(x)
        self.assertEqual(output.shape, expected.shape)
        self.assertTrue(torch.allclose(output, expected))

    def test_FlatNormWrapper_mode_is_eval_and_trans_is_none_when_change_mode_to_eval(self):
        """FlatNormWrapper-调用change_mode(EVAL)后-mode为EVAL且trans为None"""
        trans = MagicMock()
        wrapper = FlatNormWrapper(self.norm, trans)
        wrapper.change_mode(ForwardMode.EVAL)
        self.assertEqual(wrapper._mode, ForwardMode.EVAL)
        self.assertIsNone(wrapper.trans)

    def test_FlatNormWrapper_returns_norm_when_unwrapper(self):
        """FlatNormWrapper-调用unwrapper后-返回原始norm"""
        wrapper = FlatNormWrapper(self.norm)
        unwrapped = wrapper.unwrapper()
        self.assertIs(unwrapped, self.norm)

    def test_FlatNormWrapper_weight_equals_norm_weight_after_init(self):
        """FlatNormWrapper-初始化后-weight属性与norm.weight一致"""
        wrapper = FlatNormWrapper(self.norm)
        self.assertTrue(torch.equal(wrapper.weight, self.norm.weight))

    def test_FlatNormWrapper_bias_equals_norm_bias_after_init(self):
        """FlatNormWrapper-初始化后-bias属性与norm.bias一致"""
        wrapper = FlatNormWrapper(self.norm)
        if self.norm.bias is not None:
            self.assertTrue(torch.equal(wrapper.bias, self.norm.bias))


if __name__ == '__main__':
    unittest.main()
