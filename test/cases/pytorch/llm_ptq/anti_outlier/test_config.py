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

from msmodelslim.pytorch.llm_ptq.anti_outlier.config import (
    AntiOutlierConfig,
    AntiMethods,
)


class TestAntiMethods(unittest.TestCase):
    """AntiMethods枚举测试类"""

    def test_enum_values_when_accessed_then_returns_correct_string(self):
        """测试枚举值与字符串对应关系"""
        self.assertEqual(AntiMethods.M1.value, "m1")
        self.assertEqual(AntiMethods.M2.value, "m2")
        self.assertEqual(AntiMethods.M3.value, "m3")
        self.assertEqual(AntiMethods.M4.value, "m4")
        self.assertEqual(AntiMethods.M5.value, "m5")
        self.assertEqual(AntiMethods.M6.value, "m6")

    def test_enum_count_when_accessed_then_returns_six(self):
        """测试枚举成员数量为6"""
        self.assertEqual(len(AntiMethods), 6)

    def test_enum_is_str_subclass_when_checked_then_returns_true(self):
        """测试AntiMethods是str的子类"""
        self.assertTrue(issubclass(AntiMethods, str))
        self.assertEqual(AntiMethods.M2, "m2")


class TestAntiOutlierConfigInit(unittest.TestCase):
    """AntiOutlierConfig初始化测试类"""

    def test_init_given_default_params_when_constructed_then_success(self):
        """测试默认参数构造成功"""
        cfg = AntiOutlierConfig()
        self.assertEqual(cfg.w_bit, 8)
        self.assertEqual(cfg.a_bit, 8)
        self.assertEqual(cfg.anti_method, "m2")
        self.assertEqual(cfg.dev_type, "cpu")
        self.assertIsNone(cfg.dev_id)
        self.assertTrue(cfg.w_sym)
        self.assertEqual(cfg.disable_anti_names, [])
        self.assertTrue(cfg.w_signed)
        self.assertTrue(cfg.a_signed)
        self.assertFalse(cfg.a_sym)
        self.assertEqual(cfg.alpha, 0.5)
        self.assertEqual(cfg.os_k, 100)
        self.assertFalse(cfg.ch_align)
        self.assertTrue(cfg.w_adjust)

    def test_init_given_custom_w_bit_when_constructed_then_stores_value(self):
        """测试自定义w_bit参数"""
        cfg = AntiOutlierConfig(w_bit=4, anti_method="m3")
        self.assertEqual(cfg.w_bit, 4)

    def test_init_given_custom_a_bit_when_constructed_then_stores_value(self):
        """测试自定义a_bit参数"""
        cfg = AntiOutlierConfig(a_bit=8)
        self.assertEqual(cfg.a_bit, 8)

    def test_init_given_m3_method_when_a_bit_16_then_success(self):
        """测试m3方法允许a_bit=16"""
        cfg = AntiOutlierConfig(anti_method="m3", a_bit=16, w_sym=False)
        self.assertEqual(cfg.a_bit, 16)

    def test_init_given_disable_anti_names_when_constructed_then_stores_list(self):
        """测试disable_anti_names参数"""
        names = ["layer1", "layer2"]
        cfg = AntiOutlierConfig(disable_anti_names=names)
        self.assertEqual(cfg.disable_anti_names, names)

    def test_init_given_flex_config_when_constructed_then_stores_config(self):
        """测试flex_config参数"""
        flex = {"alpha": 0.5, "beta": 0.3}
        cfg = AntiOutlierConfig(flex_config=flex)
        self.assertEqual(cfg.flex_config["alpha"], 0.5)
        self.assertEqual(cfg.flex_config["beta"], 0.3)

    def test_init_given_m5_method_when_constructed_then_ch_align_false(self):
        """测试m5方法设置ch_align为False"""
        cfg = AntiOutlierConfig(anti_method="m5")
        self.assertFalse(cfg.ch_align)


class TestAntiOutlierConfigValidation(unittest.TestCase):
    """AntiOutlierConfig参数校验测试类"""

    def test_init_given_invalid_anti_method_when_constructed_then_raises_value_error(self):
        """测试无效anti_method抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            AntiOutlierConfig(anti_method="invalid")
        self.assertIn("anti_method", str(cm.exception))

    def test_init_given_invalid_w_bit_type_when_constructed_then_raises_type_error(self):
        """测试非int类型w_bit抛出TypeError"""
        with self.assertRaises(TypeError):
            AntiOutlierConfig(w_bit="8")

    def test_init_given_invalid_a_bit_type_when_constructed_then_raises_type_error(self):
        """测试非int类型a_bit抛出TypeError"""
        with self.assertRaises(TypeError):
            AntiOutlierConfig(a_bit="8")

    def test_init_given_invalid_anti_method_type_when_constructed_then_raises_type_error(self):
        """测试非str类型anti_method抛出TypeError"""
        with self.assertRaises(TypeError):
            AntiOutlierConfig(anti_method=123)

    def test_init_given_invalid_w_sym_type_when_constructed_then_raises_type_error(self):
        """测试非bool类型w_sym抛出TypeError"""
        with self.assertRaises(TypeError):
            AntiOutlierConfig(w_sym="True")

    def test_init_given_invalid_w_bit_when_non_m3_then_raises_value_error(self):
        """测试非m3方法下w_bit不为4或8时抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            AntiOutlierConfig(w_bit=16, anti_method="m2")
        self.assertIn("w_bit must be 8 or 4", str(cm.exception))

    def test_init_given_invalid_w_bit_when_m3_then_raises_value_error(self):
        """测试m3方法下w_bit不为4或8时抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            AntiOutlierConfig(w_bit=16, anti_method="m3", w_sym=False)
        self.assertIn("w_bit must be 4 or 8", str(cm.exception))

    def test_init_given_invalid_a_bit_when_non_m3_then_raises_value_error(self):
        """测试非m3方法下a_bit不为8时抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            AntiOutlierConfig(a_bit=16, anti_method="m2")
        self.assertIn("a_bit must be 8", str(cm.exception))

    def test_init_given_w_sym_false_when_non_m3_then_raises_value_error(self):
        """测试非m3方法下w_sym=False抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            AntiOutlierConfig(w_sym=False, anti_method="m2")
        self.assertIn("w_sym", str(cm.exception))

    def test_init_given_w_sym_false_when_m3_then_success(self):
        """测试m3方法下w_sym=False不抛异常"""
        cfg = AntiOutlierConfig(anti_method="m3", w_sym=False)
        self.assertFalse(cfg.w_sym)


class TestAntiOutlierConfigSetupFlexConfig(unittest.TestCase):
    """AntiOutlierConfig.setup_flex_config静态方法测试类"""

    def test_setup_flex_config_given_none_when_called_then_returns_default(self):
        """测试None输入返回默认配置"""
        result = AntiOutlierConfig.setup_flex_config(None)
        self.assertIn("alpha", result)
        self.assertIn("beta", result)
        self.assertIsNone(result["alpha"])
        self.assertIsNone(result["beta"])

    def test_setup_flex_config_given_empty_dict_when_called_then_returns_default(self):
        """测试空字典输入返回默认配置"""
        result = AntiOutlierConfig.setup_flex_config({})
        self.assertIn("alpha", result)
        self.assertIn("beta", result)

    def test_setup_flex_config_given_valid_config_when_called_then_preserves_values(self):
        """测试有效配置保留用户值"""
        result = AntiOutlierConfig.setup_flex_config({"alpha": 0.5})
        self.assertEqual(result["alpha"], 0.5)
        self.assertIn("beta", result)

    def test_setup_flex_config_given_invalid_key_when_called_then_raises_value_error(self):
        """测试无效key抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            AntiOutlierConfig.setup_flex_config({"invalid_key": 1.0})
        self.assertIn("not supported", str(cm.exception))


if __name__ == '__main__':
    unittest.main()
