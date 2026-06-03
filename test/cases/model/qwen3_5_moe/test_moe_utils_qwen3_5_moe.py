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

try:
    import torch
except ModuleNotFoundError as e:
    raise unittest.SkipTest("torch is not installed; skip qwen3_5_moe moe_utils unit tests") from e

from msmodelslim.model.qwen3_5_moe.moe_utils import (
    Qwen3_5MoeExpertMLP,
    Qwen3_5MoeSparseMoeBlockWithMLP,
    Qwen3_5MoeTopKRouter,
    convert_experts_to_mlp,
)


class MoeDummyConfig:
    """MoE配置桩"""

    def __init__(self):
        self.hidden_size = 64
        self.num_experts = 2
        self.num_experts_per_tok = 1
        self.moe_intermediate_size = 128
        self.shared_expert_intermediate_size = 64
        self.hidden_act = "silu"


class TestQwen3_5MoeExpertMLP(unittest.TestCase):
    """测试Qwen3_5MoeExpertMLP"""

    def test_forward_with_valid_input_when_called_then_return_same_batch_dim(self):
        """正常：forward应返回与输入相同batch维度"""
        expert = Qwen3_5MoeExpertMLP(64, 128, torch.nn.functional.silu)
        x = torch.randn(4, 64)

        out = expert(x)

        self.assertEqual(out.shape, (4, 64))


class TestQwen3_5MoeTopKRouter(unittest.TestCase):
    """测试Qwen3_5MoeTopKRouter"""

    def test_forward_with_valid_hidden_states_when_called_then_return_router_outputs(self):
        """正常：应返回router_logits、scores和indices"""
        router = Qwen3_5MoeTopKRouter(MoeDummyConfig())
        hidden = torch.randn(8, 64)

        logits, scores, indices = router(hidden)

        self.assertEqual(logits.shape[0], 8)
        self.assertEqual(scores.shape[0], 8)
        self.assertEqual(indices.shape[0], 8)


class TestQwen3_5MoeSparseMoeBlockWithMLP(unittest.TestCase):
    """测试Qwen3_5MoeSparseMoeBlockWithMLP"""

    def setUp(self):
        self.config = MoeDummyConfig()
        self.block = Qwen3_5MoeSparseMoeBlockWithMLP(self.config)

    def test_forward_with_valid_input_when_called_then_return_hidden_shape(self):
        """正常：forward应返回(batch, seq, hidden)形状"""
        hidden = torch.randn(2, 4, 64)

        out = self.block(hidden)

        self.assertEqual(out.shape, hidden.shape)

    def test_forward_with_single_token_when_called_then_handle_batch_one(self):
        """边界：单token序列应正常处理"""
        hidden = torch.randn(1, 1, 64)

        out = self.block(hidden)

        self.assertEqual(out.shape, (1, 1, 64))


class TestConvertExpertsToMlp(unittest.TestCase):
    """测试convert_experts_to_mlp函数"""

    def test_convert_experts_to_mlp_when_called_then_copy_weights(self):
        """正常：应复制gate/up/down及shared expert权重"""
        config = MoeDummyConfig()
        original = MagicMock()
        original.gate.weight = torch.randn(config.num_experts, config.hidden_size)
        original.experts.gate_up_proj = torch.randn(
            config.num_experts, config.moe_intermediate_size * 2, config.hidden_size
        )
        original.experts.down_proj = torch.randn(config.num_experts, config.hidden_size, config.moe_intermediate_size)
        original.shared_expert.gate_proj.weight = torch.randn(config.moe_intermediate_size, config.hidden_size)
        original.shared_expert.up_proj.weight = torch.randn(config.moe_intermediate_size, config.hidden_size)
        original.shared_expert.down_proj.weight = torch.randn(config.hidden_size, config.moe_intermediate_size)
        original.shared_expert_gate.weight = torch.randn(1, config.hidden_size)

        result = convert_experts_to_mlp(original, config)

        self.assertIsInstance(result, Qwen3_5MoeSparseMoeBlockWithMLP)
        torch.testing.assert_close(result.gate.weight, original.gate.weight, rtol=0, atol=0)

    def test_convert_experts_to_mlp_with_two_experts_when_called_then_create_module_list(self):
        """边界：多专家配置应创建对应数量experts"""
        config = MoeDummyConfig()
        config.num_experts = 3
        original = MagicMock()
        original.gate.weight = torch.randn(3, 64)
        original.experts.gate_up_proj = torch.randn(3, 256, 64)
        original.experts.down_proj = torch.randn(3, 64, 128)
        original.shared_expert.gate_proj.weight = torch.randn(128, 64)
        original.shared_expert.up_proj.weight = torch.randn(128, 64)
        original.shared_expert.down_proj.weight = torch.randn(64, 128)
        original.shared_expert_gate.weight = torch.randn(1, 64)

        result = convert_experts_to_mlp(original, config)

        self.assertEqual(len(result.experts), 3)
