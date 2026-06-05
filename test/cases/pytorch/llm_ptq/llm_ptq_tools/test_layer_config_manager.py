#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=no-member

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

from torch import nn

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.layer_config_manager import LayerConfigManager


class TestLayerConfigManagerInit(unittest.TestCase):
    """LayerConfigManager初始化测试类"""

    def test_init_given_default_params_when_constructed_then_uses_defaults(self):
        """测试默认参数构造"""
        manager = LayerConfigManager()
        self.assertEqual(manager.mix_cfg, {})
        self.assertEqual(manager.rollback_names, [])
        self.assertEqual(manager.layer_cfg, {})
        self.assertIn('default', manager.cfg_store)
        self.assertIn('rollback', manager.cfg_store)

    def test_init_given_custom_mix_cfg_when_constructed_then_stores_config(self):
        """测试自定义mix_cfg"""
        mix_cfg = {"layer1": "w8a16"}
        manager = LayerConfigManager(mix_cfg=mix_cfg)
        self.assertEqual(manager.mix_cfg, mix_cfg)

    def test_init_given_custom_rollback_names_when_constructed_then_stores_names(self):
        """测试自定义rollback_names"""
        names = ["layer1", "layer2"]
        manager = LayerConfigManager(rollback_names=names)
        self.assertEqual(manager.rollback_names, names)

    def test_init_given_custom_cfg_store_when_constructed_then_stores_store(self):
        """测试自定义cfg_store"""
        custom_cfg = QuantConfig(w_bit=8, a_bit=16)
        store = {"custom": custom_cfg, "default": QuantConfig(w_bit=8, a_bit=8)}
        manager = LayerConfigManager(cfg_store=store)
        self.assertIn("custom", manager.cfg_store)
        self.assertEqual(manager.cfg_store["custom"].a_bit, 16)


class TestLayerConfigManagerConvertToW8A8(unittest.TestCase):
    """LayerConfigManager.convert_to_w8a8静态方法测试类"""

    def test_convert_to_w8a8_given_any_config_when_called_then_returns_w8a8_config(self):
        """测试转换为w8a8配置"""
        cfg = QuantConfig(w_bit=4, a_bit=16)
        result = LayerConfigManager.convert_to_w8a8(cfg)
        self.assertEqual(result.w_bit, 8)
        self.assertEqual(result.a_bit, 8)
        self.assertFalse(result.is_dynamic)

    def test_convert_to_w8a8_given_input_config_when_called_then_does_not_modify_original(self):
        """测试转换不修改原始配置"""
        cfg = QuantConfig(w_bit=4, a_bit=16)
        original_w_bit = cfg.w_bit
        LayerConfigManager.convert_to_w8a8(cfg)
        self.assertEqual(cfg.w_bit, original_w_bit)


class TestLayerConfigManagerConvertToW816(unittest.TestCase):
    """LayerConfigManager.convert_to_w816静态方法测试类"""

    def test_convert_to_w816_given_any_config_when_called_then_returns_w816_config(self):
        """测试转换为w8a16配置"""
        cfg = QuantConfig(w_bit=8, a_bit=8)
        result = LayerConfigManager.convert_to_w816(cfg)
        self.assertEqual(result.w_bit, 8)
        self.assertEqual(result.a_bit, 16)


class TestLayerConfigManagerConvertToW8A8Dynamic(unittest.TestCase):
    """LayerConfigManager.convert_to_w8a8_dynamic静态方法测试类"""

    def test_convert_to_w8a8_dynamic_given_any_config_when_called_then_returns_dynamic_config(self):
        """测试转换为w8a8动态配置"""
        cfg = QuantConfig(w_bit=8, a_bit=8)
        result = LayerConfigManager.convert_to_w8a8_dynamic(cfg)
        self.assertEqual(result.w_bit, 8)
        self.assertEqual(result.a_bit, 8)
        self.assertTrue(result.is_dynamic)


class TestLayerConfigManagerResolveCfgReference(unittest.TestCase):
    """LayerConfigManager.resolve_cfg_reference静态方法测试类"""

    def test_resolve_cfg_reference_given_valid_name_when_called_then_returns_config(self):
        """测试有效名称返回配置"""
        custom_cfg = QuantConfig(w_bit=4, a_bit=16)
        cfg_store = {"custom": custom_cfg}
        result = LayerConfigManager.resolve_cfg_reference("custom", cfg_store)
        self.assertEqual(result.w_bit, 4)
        self.assertEqual(result.a_bit, 16)

    def test_resolve_cfg_reference_given_invalid_name_when_called_then_raises_value_error(self):
        """测试无效名称抛出ValueError"""
        cfg_store = {"custom": QuantConfig(w_bit=4, a_bit=16)}
        with self.assertRaises(ValueError) as cm:
            LayerConfigManager.resolve_cfg_reference("nonexistent", cfg_store)
        self.assertIn("not found", str(cm.exception))


class TestLayerConfigManagerBuildLayerConfig(unittest.TestCase):
    """LayerConfigManager.build_layer_config方法测试类"""

    def test_build_layer_config_given_rollback_name_when_called_then_returns_rollback_config(self):
        """测试rollback层返回rollback配置"""
        manager = LayerConfigManager(rollback_names=["layer1"])
        result = manager.build_layer_config("layer1")
        self.assertEqual(result.w_bit, 16)
        self.assertEqual(result.a_bit, 16)

    def test_build_layer_config_given_mix_cfg_exact_match_when_called_then_returns_matched_config(self):
        """测试mix_cfg精确匹配返回对应配置"""
        mix_cfg = {"layer1": "w8a16"}
        manager = LayerConfigManager(mix_cfg=mix_cfg)
        result = manager.build_layer_config("layer1")
        self.assertEqual(result.w_bit, 8)
        self.assertEqual(result.a_bit, 16)

    def test_build_layer_config_given_mix_cfg_pattern_match_when_called_then_returns_matched_config(self):
        """测试mix_cfg通配符匹配返回对应配置"""
        mix_cfg = {"layers.*": "w8a16"}
        manager = LayerConfigManager(mix_cfg=mix_cfg)
        result = manager.build_layer_config("layers.0")
        self.assertEqual(result.w_bit, 8)
        self.assertEqual(result.a_bit, 16)

    def test_build_layer_config_given_no_match_when_called_then_returns_default_config(self):
        """测试无匹配返回默认配置"""
        manager = LayerConfigManager()
        result = manager.build_layer_config("unknown_layer")
        self.assertEqual(result.w_bit, 8)
        self.assertEqual(result.a_bit, 8)


class TestLayerConfigManagerGetLayerConfig(unittest.TestCase):
    """LayerConfigManager.get_layer_config方法测试类"""

    def test_get_layer_config_given_existing_layer_when_called_then_returns_cached_config(self):
        """测试已缓存层返回缓存配置"""
        manager = LayerConfigManager()
        cached_cfg = QuantConfig(w_bit=4, a_bit=16)
        manager.layer_cfg["layer1"] = cached_cfg
        result = manager.get_layer_config("layer1")
        self.assertEqual(result.w_bit, 4)
        self.assertEqual(result.a_bit, 16)

    def test_get_layer_config_given_nonexistent_layer_when_called_then_returns_default_config(self):
        """测试未缓存层返回默认配置"""
        manager = LayerConfigManager()
        result = manager.get_layer_config("nonexistent")
        self.assertEqual(result.w_bit, 8)
        self.assertEqual(result.a_bit, 8)


class TestLayerConfigManagerBuildConfigMap(unittest.TestCase):
    """LayerConfigManager.build_config_map方法测试类"""

    def test_build_config_map_given_model_when_called_then_populates_layer_cfg(self):
        """测试构建配置映射"""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 30),
        )
        manager = LayerConfigManager()
        manager.build_config_map(model)
        self.assertIn("0", manager.layer_cfg)
        self.assertIn("2", manager.layer_cfg)
        self.assertNotIn("1", manager.layer_cfg)  # ReLU不是Linear

    def test_build_config_map_given_model_with_mix_cfg_when_called_then_applies_rules(self):
        """测试构建配置映射应用mix_cfg规则"""
        model = nn.Sequential(nn.Linear(10, 20))
        mix_cfg = {"0": "w8a16"}
        manager = LayerConfigManager(mix_cfg=mix_cfg)
        manager.build_config_map(model)
        self.assertEqual(manager.layer_cfg["0"].a_bit, 16)


class TestLayerConfigManagerW4A8Convert(unittest.TestCase):
    """LayerConfigManager w4a8转换方法测试类"""

    def test_w4a8_dynamic_convert_to_w8a8_dynamic_when_called_then_returns_dynamic_config(self):
        """测试w4a8动态转w8a8动态"""
        cfg = QuantConfig(w_bit=4, a_bit=8, is_dynamic=True, open_outlier=False, is_lowbit=True, group_size=64)
        result = LayerConfigManager.w4a8_dynamic_convert_to_w8a8_dynamic(cfg)
        self.assertEqual(result.w_bit, 8)
        self.assertEqual(result.a_bit, 8)
        self.assertTrue(result.is_dynamic)

    def test_w4a8_dynamic_convert_to_w8a8_when_called_then_returns_static_config(self):
        """测试w4a8动态转w8a8静态"""
        cfg = QuantConfig(w_bit=4, a_bit=8, is_dynamic=True, open_outlier=False, is_lowbit=True, group_size=64)
        result = LayerConfigManager.w4a8_dynamic_convert_to_w8a8(cfg)
        self.assertEqual(result.w_bit, 8)
        self.assertEqual(result.a_bit, 8)
        self.assertFalse(result.is_dynamic)


if __name__ == '__main__':
    unittest.main()
