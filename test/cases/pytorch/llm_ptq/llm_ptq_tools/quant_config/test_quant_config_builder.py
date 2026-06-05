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

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig

# QuantConfig通过__dict__.update()动态设置属性，pylint无法静态识别
# pylint: disable=no-member


class TestQuantConfigInit(unittest.TestCase):
    """QuantConfig初始化测试类"""

    def test_init_given_default_params_when_constructed_then_sets_w8a8(self):
        """测试默认参数构造W8A8"""
        cfg = QuantConfig()
        self.assertEqual(cfg.w_bit, 8)
        self.assertEqual(cfg.a_bit, 8)
        self.assertTrue(cfg.w_sym)

    def test_init_given_w4a16_params_when_constructed_then_sets_w4a16(self):
        """测试W4A16参数构造"""
        cfg = QuantConfig(w_bit=4, a_bit=16)
        self.assertEqual(cfg.w_bit, 4)
        self.assertEqual(cfg.a_bit, 16)

    def test_init_given_disable_names_when_constructed_then_stores_names(self):
        """测试disable_names参数"""
        names = ["layer1", "layer2"]
        cfg = QuantConfig(disable_names=names)
        self.assertEqual(cfg.disable_names, names)

    def test_init_given_dev_type_cpu_when_constructed_then_stores_device(self):
        """测试cpu设备类型"""
        cfg = QuantConfig(dev_type='cpu')
        self.assertIn('cpu', cfg.device)


class TestQuantConfigWeightQuant(unittest.TestCase):
    """QuantConfig.weight_quant方法测试类"""

    def test_weight_quant_given_default_params_when_called_then_returns_self(self):
        """测试weight_quant返回self（链式调用）"""
        cfg = QuantConfig()
        result = cfg.weight_quant()
        self.assertIs(result, cfg)

    def test_weight_quant_given_default_params_when_called_then_sets_model_quant_type(self):
        """测试weight_quant设置模型量化类型"""
        cfg = QuantConfig(w_bit=8, a_bit=16)
        cfg.weight_quant()
        self.assertIsNotNone(cfg.model_quant_type)

    def test_weight_quant_given_gptq_method_when_called_then_sets_hessian(self):
        """测试GPTQ方法设置hessian"""
        cfg = QuantConfig(w_bit=4, a_bit=16)
        cfg.weight_quant(w_method='GPTQ')
        self.assertTrue(cfg.w_hessian)

    def test_weight_quant_given_minmax_method_when_called_then_no_hessian(self):
        """测试MinMax方法不设置hessian"""
        cfg = QuantConfig(w_bit=8, a_bit=16)
        cfg.weight_quant(w_method='MinMax')
        self.assertFalse(cfg.w_hessian)


class TestQuantConfigWeightActivationQuant(unittest.TestCase):
    """QuantConfig.weight_activation_quant方法测试类"""

    def test_weight_activation_quant_given_default_params_when_called_then_returns_self(self):
        """测试weight_activation_quant返回self"""
        cfg = QuantConfig()
        result = cfg.weight_activation_quant()
        self.assertIs(result, cfg)

    def test_weight_activation_quant_given_dynamic_when_called_then_sets_dynamic(self):
        """测试动态量化设置"""
        cfg = QuantConfig()
        cfg.weight_activation_quant(is_dynamic=True)
        self.assertTrue(cfg.is_dynamic)


class TestQuantConfigSparseQuant(unittest.TestCase):
    """QuantConfig.sparse_quant方法测试类"""

    def test_sparse_quant_given_default_params_when_called_then_returns_self(self):
        """测试sparse_quant返回self"""
        cfg = QuantConfig(w_bit=4, a_bit=8, co_sparse=True)
        result = cfg.sparse_quant()
        self.assertIs(result, cfg)

    def test_sparse_quant_given_co_sparse_when_called_then_sets_sparse(self):
        """测试稀疏量化设置"""
        cfg = QuantConfig(w_bit=4, a_bit=8, co_sparse=True)
        cfg.sparse_quant()
        self.assertTrue(cfg.co_sparse)


class TestQuantConfigKvQuant(unittest.TestCase):
    """QuantConfig.kv_quant方法测试类"""

    def test_kv_quant_given_default_params_when_called_then_returns_self(self):
        """测试kv_quant返回self"""
        cfg = QuantConfig()
        result = cfg.kv_quant()
        self.assertIs(result, cfg)

    def test_kv_quant_when_called_then_sets_use_kvcache_quant(self):
        """测试kv_quant设置kvcache量化"""
        cfg = QuantConfig()
        cfg.kv_quant()
        self.assertTrue(cfg.use_kvcache_quant)


class TestQuantConfigFaQuant(unittest.TestCase):
    """QuantConfig.fa_quant方法测试类"""

    def test_fa_quant_given_default_params_when_called_then_returns_self(self):
        """测试fa_quant返回self"""
        cfg = QuantConfig()
        result = cfg.fa_quant()
        self.assertIs(result, cfg)

    def test_fa_quant_when_called_then_sets_use_fa_quant(self):
        """测试fa_quant设置FA量化"""
        cfg = QuantConfig()
        cfg.fa_quant()
        self.assertTrue(cfg.use_fa_quant)


class TestQuantConfigSimulateTp(unittest.TestCase):
    """QuantConfig.simulate_tp方法测试类"""

    def test_simulate_tp_given_valid_params_when_called_then_returns_self(self):
        """测试simulate_tp返回self"""
        cfg = QuantConfig()
        result = cfg.simulate_tp(tp_size=2)
        self.assertIs(result, cfg)

    def test_simulate_tp_when_called_then_sets_tp_size(self):
        """测试simulate_tp设置tp_size"""
        cfg = QuantConfig()
        cfg.simulate_tp(tp_size=4)
        self.assertEqual(cfg.tp_size, 4)


class TestQuantConfigChaining(unittest.TestCase):
    """QuantConfig链式调用测试类"""

    def test_chaining_weight_quant_then_kv_quant_when_called_then_both_applied(self):
        """测试链式调用weight_quant后kv_quant"""
        cfg = QuantConfig(w_bit=8, a_bit=16)
        cfg.weight_quant().kv_quant()
        self.assertTrue(cfg.use_kvcache_quant)

    def test_chaining_multiple_methods_when_called_then_all_applied(self):
        """测试多次链式调用"""
        cfg = QuantConfig()
        result = cfg.weight_quant().weight_activation_quant()
        self.assertIs(result, cfg)


if __name__ == '__main__':
    unittest.main()
