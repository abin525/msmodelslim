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

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_factory import QuantConfigFactory
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.base_config import BaseConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.weight_quant_config import (
    WeightQuantConfig,
)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.weight_activation_quant_config import (
    WeightActivationQuantConfig,
)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.sparse_quant_config import (
    SparseQuantConfig,
)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.kv_quant_config import KVQuantConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.fa_quant_config import FAQuantConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.simulate_tp_config import (
    SimulateTPConfig,
)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_config.quant_config_classes.timestep_quant_config import (
    TimestepQuantConfig,
)


class TestQuantConfigFactoryGetQuantConfig(unittest.TestCase):
    """QuantConfigFactory.get_quant_config方法测试类"""

    def test_get_quant_config_given_base_when_called_then_returns_base_config(self):
        """测试base返回BaseConfig"""
        result = QuantConfigFactory.get_quant_config('base')
        self.assertIsInstance(result, BaseConfig)

    def test_get_quant_config_given_weight_when_called_then_returns_weight_config(self):
        """测试weight返回WeightQuantConfig"""
        last_config = QuantConfigFactory.get_quant_config('base')
        result = QuantConfigFactory.get_quant_config('weight', last_config=last_config)
        self.assertIsInstance(result, WeightQuantConfig)

    def test_get_quant_config_given_weight_activation_when_called_then_returns_wa_config(self):
        """测试weight_activation返回WeightActivationQuantConfig"""
        last_config = QuantConfigFactory.get_quant_config('base')
        result = QuantConfigFactory.get_quant_config('weight_activation', last_config=last_config)
        self.assertIsInstance(result, WeightActivationQuantConfig)

    def test_get_quant_config_given_sparse_when_called_then_returns_sparse_config(self):
        """测试sparse返回SparseQuantConfig"""
        last_config = QuantConfigFactory.get_quant_config('base')
        result = QuantConfigFactory.get_quant_config('sparse', last_config=last_config)
        self.assertIsInstance(result, SparseQuantConfig)

    def test_get_quant_config_given_kv_when_called_then_returns_kv_config(self):
        """测试kv返回KVQuantConfig"""
        last_config = QuantConfigFactory.get_quant_config('base')
        result = QuantConfigFactory.get_quant_config('kv', last_config=last_config)
        self.assertIsInstance(result, KVQuantConfig)

    def test_get_quant_config_given_fa_quant_when_called_then_returns_fa_config(self):
        """测试fa_quant返回FAQuantConfig"""
        last_config = QuantConfigFactory.get_quant_config('base')
        result = QuantConfigFactory.get_quant_config('fa_quant', last_config=last_config)
        self.assertIsInstance(result, FAQuantConfig)

    def test_get_quant_config_given_simulate_tp_when_called_then_returns_tp_config(self):
        """测试simulate_tp返回SimulateTPConfig"""
        last_config = QuantConfigFactory.get_quant_config('base')
        result = QuantConfigFactory.get_quant_config('simulate_tp', last_config=last_config, tp_size=2)
        self.assertIsInstance(result, SimulateTPConfig)

    def test_get_quant_config_given_timestep_quant_when_called_then_returns_timestep_config(self):
        """测试timestep_quant返回TimestepQuantConfig"""
        base_config = QuantConfigFactory.get_quant_config('base', w_bit=8, a_bit=8)
        wa_config = QuantConfigFactory.get_quant_config('weight_activation', last_config=base_config)
        result = QuantConfigFactory.get_quant_config('timestep_quant', last_config=wa_config, max_dynamic_step=10)
        self.assertIsInstance(result, TimestepQuantConfig)

    def test_get_quant_config_given_invalid_description_when_called_then_raises_value_error(self):
        """测试无效描述抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            QuantConfigFactory.get_quant_config('invalid')
        self.assertIn("does not support", str(cm.exception))


class TestQuantConfigFactoryMapperConsistency(unittest.TestCase):
    """QuantConfigFactory映射一致性测试类"""

    def test_mapper_when_accessed_then_contains_all_expected_keys(self):
        """测试映射包含所有预期key"""
        expected_keys = [
            'base',
            'weight',
            'weight_activation',
            'sparse',
            'kv',
            'fa_quant',
            'simulate_tp',
            'timestep_quant',
        ]
        for key in expected_keys:
            self.assertIn(key, QuantConfigFactory.QuantConfigMapper)

    def test_mapper_values_when_accessed_then_all_are_config_classes(self):
        """测试映射值都是配置类"""
        for key, cls in QuantConfigFactory.QuantConfigMapper.items():
            self.assertTrue(callable(cls), f"Mapper value for '{key}' is not callable")


if __name__ == '__main__':
    unittest.main()
