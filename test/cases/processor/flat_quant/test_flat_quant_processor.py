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
from contextlib import nullcontext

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
                "extra_config": {'head_dim': 64, 'num_attention_heads': 8}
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


class TestQuantStrategyConfig(unittest.TestCase):
    """Unit tests for QuantStrategyConfig."""

    def test_QuantStrategyConfig_include_is_all_after_init_with_defaults(self):
        """QuantStrategyConfig-初始化后默认-include为星号列表"""
        qconfig = create_linear_qconfig()
        strategy = QuantStrategyConfig(qconfig=qconfig)
        self.assertEqual(strategy.include, ["*"])

    def test_QuantStrategyConfig_exclude_is_empty_after_init_with_defaults(self):
        """QuantStrategyConfig-初始化后默认-exclude为空列表"""
        qconfig = create_linear_qconfig()
        strategy = QuantStrategyConfig(qconfig=qconfig)
        self.assertEqual(strategy.exclude, [])

    def test_QuantStrategyConfig_include_equals_input_after_init_with_custom(self):
        """QuantStrategyConfig-初始化后自定义-include与输入一致"""
        qconfig = create_linear_qconfig()
        strategy = QuantStrategyConfig(
            qconfig=qconfig,
            include=["layer1", "layer2"],
            exclude=["layer3"]
        )
        self.assertEqual(strategy.include, ["layer1", "layer2"])
        self.assertEqual(strategy.exclude, ["layer3"])


class TestFlatQuantProcessorConfig(unittest.TestCase):
    """Unit tests for FlatQuantProcessorConfig."""

    def test_FlatQuantProcessorConfig_type_is_flatquant_after_init(self):
        """FlatQuantProcessorConfig-初始化后-type为flatquant"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.type, "flatquant")

    def test_FlatQuantProcessorConfig_include_is_all_after_init(self):
        """FlatQuantProcessorConfig-初始化后-include为星号列表"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.include, ["*"])

    def test_FlatQuantProcessorConfig_exclude_is_empty_after_init(self):
        """FlatQuantProcessorConfig-初始化后-exclude为空列表"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.exclude, [])

    def test_FlatQuantProcessorConfig_seed_is_zero_after_init(self):
        """FlatQuantProcessorConfig-初始化后-seed为0"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.seed, 0)

    def test_FlatQuantProcessorConfig_dtype_is_float32_when_deactive_amp(self):
        """FlatQuantProcessorConfig-初始化后-deactive_amp为True时dtype为float32"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.dtype, torch.float32)

    def test_FlatQuantProcessorConfig_traincast_is_nullcontext_when_deactive_amp(self):
        """FlatQuantProcessorConfig-初始化后-deactive_amp为True时traincast为nullcontext"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.traincast, nullcontext)

    def test_FlatQuantProcessorConfig_quantization_params_correct_after_init(self):
        """FlatQuantProcessorConfig-初始化后-量化参数正确"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.a_bits, 4)
        self.assertEqual(config.w_bits, 4)
        self.assertEqual(config.a_groupsize, -1)
        self.assertEqual(config.w_groupsize, -1)
        self.assertFalse(config.a_asym)
        self.assertFalse(config.w_asym)

    def test_FlatQuantProcessorConfig_training_params_correct_after_init(self):
        """FlatQuantProcessorConfig-初始化后-训练参数正确"""
        config = FlatQuantProcessorConfig()
        self.assertEqual(config.epochs, 10)
        self.assertEqual(config.cali_bsz, 4)
        self.assertEqual(config.flat_lr, 1e-3)
        self.assertIsNone(config.nsamples)

    def test_FlatQuantProcessorConfig_transformation_params_correct_after_init(self):
        """FlatQuantProcessorConfig-初始化后-变换参数正确"""
        config = FlatQuantProcessorConfig()
        self.assertTrue(config.add_diag)
        self.assertTrue(config.lwc)
        self.assertTrue(config.lac)
        self.assertEqual(config.diag_init, "one_style")
        self.assertEqual(config.diag_alpha, 0.3)
        self.assertTrue(config.warmup)
        self.assertEqual(config.tran_type, "svd")

    def test_FlatQuantProcessorConfig_model_config_allows_arbitrary_types(self):
        """FlatQuantProcessorConfig-初始化后-模型配置允许任意类型"""
        config = FlatQuantProcessorConfig()
        self.assertTrue(config.model_config.get("arbitrary_types_allowed", False))


class TestFlatQuantProcessor(unittest.TestCase):
    """Unit tests for FlatQuantProcessor."""

    def setUp(self):
        self.model = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        self.config = FlatQuantProcessorConfig()
        self.adapter = MockFlatQuantAdapter()

    def test_FlatQuantProcessor_model_equals_input_after_init(self):
        """FlatQuantProcessor-初始化后-model与输入一致"""
        processor = FlatQuantProcessor(self.model, self.config, self.adapter)
        self.assertIs(processor.model, self.model)

    def test_FlatQuantProcessor_config_equals_input_after_init(self):
        """FlatQuantProcessor-初始化后-config与输入一致"""
        processor = FlatQuantProcessor(self.model, self.config, self.adapter)
        self.assertIs(processor.config, self.config)

    def test_FlatQuantProcessor_adapter_equals_input_after_init(self):
        """FlatQuantProcessor-初始化后-adapter与输入一致"""
        processor = FlatQuantProcessor(self.model, self.config, self.adapter)
        self.assertIs(processor.adapter, self.adapter)

    def test_FlatQuantProcessor_returns_false_when_need_kv_cache(self):
        """FlatQuantProcessor-调用need_kv_cache-返回False"""
        processor = FlatQuantProcessor(self.model, self.config, self.adapter)
        self.assertFalse(processor.need_kv_cache())

    def test_FlatQuantProcessor_model_in_eval_mode_after_pre_run(self):
        """FlatQuantProcessor-调用pre_run后-模型处于eval模式"""
        processor = FlatQuantProcessor(self.model, self.config, self.adapter)
        processor.pre_run()
        self.assertFalse(self.model.training)


if __name__ == '__main__':
    unittest.main()
