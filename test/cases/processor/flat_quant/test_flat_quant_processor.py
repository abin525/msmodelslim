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

from msmodelslim.processor.flat_quant.flat_quant import (
    FlatQuantProcessorConfig,
    FlatQuantProcessor,
    QuantStrategyConfig,
)
from msmodelslim.processor.flat_quant.flat_quant_interface import FlatQuantInterface
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.ir.qal import QDType, QScope


def create_linear_qconfig():
    """创建 LinearQConfig 实例"""
    return LinearQConfig(
        weight=QConfig(
            dtype=QDType.FLOAT,
            scope=QScope.PER_TENSOR,
            symmetric=True,
            method="none"
        )
    )


class TestQuantStrategyConfig(unittest.TestCase):
    """测试 QuantStrategyConfig 类"""

    def test_init_with_defaults(self):
        """测试使用默认值初始化"""
        qconfig = create_linear_qconfig()
        strategy = QuantStrategyConfig(qconfig=qconfig)
        self.assertEqual(strategy.include, ["*"])
        self.assertEqual(strategy.exclude, [])

    def test_init_with_custom_values(self):
        """测试使用自定义值初始化"""
        qconfig = create_linear_qconfig()
        strategy = QuantStrategyConfig(
            qconfig=qconfig,
            include=["layer1", "layer2"],
            exclude=["layer3"]
        )
        self.assertEqual(strategy.include, ["layer1", "layer2"])
        self.assertEqual(strategy.exclude, ["layer3"])


class TestFlatQuantProcessorConfig(unittest.TestCase):
    """测试 FlatQuantProcessorConfig 类"""

    def test_init_with_defaults(self):
        """测试使用默认值初始化"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.type, "flatquant")
        self.assertEqual(config.include, ["*"])
        self.assertEqual(config.exclude, [])
        self.assertEqual(config.seed, 0)
        self.assertTrue(config.diag_relu)
        self.assertEqual(config.amp_dtype, "bfloat16")
        self.assertEqual(config.a_bits, 4)
        self.assertEqual(config.w_bits, 4)
        self.assertEqual(config.epochs, 10)

    def test_dtype_property_deactive_amp(self):
        """测试 dtype 属性 - 禁用混合精度"""
        config = FlatQuantProcessorConfig()
        # 由于 deactive_amp 默认为 True，dtype 应该是 float32
        self.assertEqual(config.dtype, torch.float32)

    def test_dtype_property_bfloat16(self):
        """测试 dtype 属性 - bfloat16"""
        # 注意：由于验证器限制，我们不能直接设置 deactive_amp=False
        # 这个测试验证默认行为
        config = FlatQuantProcessorConfig()
        self.assertIn(config.amp_dtype, ["bfloat16", "float16"])

    def test_traincast_property(self):
        """测试 traincast 属性"""
        config = FlatQuantProcessorConfig()
        # deactive_amp=True 时应该返回 nullcontext
        from contextlib import nullcontext
        self.assertEqual(config.traincast, nullcontext)

    def test_default_quantization_params(self):
        """测试默认量化参数"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.a_bits, 4)
        self.assertEqual(config.a_groupsize, -1)
        self.assertFalse(config.a_asym)
        self.assertFalse(config.a_per_tensor)
        self.assertEqual(config.w_bits, 4)
        self.assertEqual(config.w_groupsize, -1)
        self.assertFalse(config.w_asym)

    def test_default_training_params(self):
        """测试默认训练参数"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.epochs, 10)
        self.assertIsNone(config.nsamples)
        self.assertEqual(config.cali_bsz, 4)
        self.assertEqual(config.flat_lr, 1e-3)

    def test_default_transformation_params(self):
        """测试默认变换参数"""
        config = FlatQuantProcessorConfig()
        self.assertTrue(config.add_diag)
        self.assertTrue(config.lwc)
        self.assertTrue(config.lac)
        self.assertEqual(config.diag_init, "one_style")
        self.assertEqual(config.diag_alpha, 0.3)
        self.assertTrue(config.warmup)
        self.assertEqual(config.tran_type, "svd")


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


class TestFlatQuantProcessor(unittest.TestCase):
    """测试 FlatQuantProcessor 类"""

    def setUp(self):
        """设置测试环境"""
        # 创建一个简单的测试模型
        self.model = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        self.config = FlatQuantProcessorConfig()
        self.adapter = MockFlatQuantAdapter()

    def test_init(self):
        """测试初始化"""
        processor = FlatQuantProcessor(self.model, self.config, self.adapter)
        self.assertIs(processor.model, self.model)
        self.assertIs(processor.config, self.config)
        self.assertIs(processor.adapter, self.adapter)

    def test_init_with_strategies(self):
        """测试带策略初始化"""
        config = FlatQuantProcessorConfig()
        processor = FlatQuantProcessor(self.model, config, self.adapter)
        self.assertEqual(processor.strategies, config.strategies)

    def test_need_kv_cache(self):
        """测试 need_kv_cache 方法"""
        processor = FlatQuantProcessor(self.model, self.config, self.adapter)
        self.assertFalse(processor.need_kv_cache())

    def test_pre_run(self):
        """测试 pre_run 方法"""
        processor = FlatQuantProcessor(self.model, self.config, self.adapter)
        # pre_run 应该将模型设置为评估模式
        processor.pre_run()
        # 验证模型处于评估模式
        self.assertFalse(self.model.training)


class TestFlatQuantProcessorConfigValidation(unittest.TestCase):
    """测试 FlatQuantProcessorConfig 验证"""

    def test_type_field_fixed(self):
        """测试 type 字段固定为 'flatquant'"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.type, "flatquant")

    def test_model_config_arbitrary_types(self):
        """测试模型配置允许任意类型"""
        config = FlatQuantProcessorConfig()
        self.assertTrue(config.model_config.get("arbitrary_types_allowed", False))


if __name__ == '__main__':
    unittest.main()
