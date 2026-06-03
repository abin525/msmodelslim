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

import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
    from torch import nn
except ModuleNotFoundError as e:
    raise unittest.SkipTest("torch is not installed; skip qwen3_5_mtp modeling unit tests") from e


def _setup_transformers_modeling_mocks():
    qwen35 = types.ModuleType("transformers.models.qwen3_5.modeling_qwen3_5")

    class _StubRMSNorm(nn.Module):
        def __init__(self, hidden_size, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size))

        def forward(self, x):
            return x

    class _StubRotaryEmb(nn.Module):
        def forward(self, x, position_ids=None):
            return (x, x)

    class _StubAttention(nn.Module):
        def __init__(self, config, layer_idx=0):
            super().__init__()
            self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        def forward(self, hidden_states, **kwargs):
            return hidden_states, None

    class _StubMLP(nn.Module):
        def __init__(self, config, intermediate_size=None):
            super().__init__()
            self.gate_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        def forward(self, x):
            return x

    qwen35.Qwen3_5RMSNorm = _StubRMSNorm
    qwen35.Qwen3_5TextRotaryEmbedding = _StubRotaryEmb
    qwen35.Qwen3_5Attention = _StubAttention
    qwen35.Qwen3_5MLP = _StubMLP
    sys.modules["transformers.models.qwen3_5.modeling_qwen3_5"] = qwen35

    if "transformers.models.qwen3_5" not in sys.modules:
        pkg = types.ModuleType("transformers.models.qwen3_5")
        pkg.modeling_qwen3_5 = qwen35
        sys.modules["transformers.models.qwen3_5"] = pkg


_setup_transformers_modeling_mocks()

try:
    from msmodelslim.model.qwen3_5_moe.modeling_qwen3_5_mtp import (
        Qwen3_5MultiTokenPredictor,
        Qwen3_5MtpForCausalLM,
    )

    _MTP_IMPORT_OK = True
except Exception:
    Qwen3_5MultiTokenPredictor = None
    Qwen3_5MtpForCausalLM = None
    _MTP_IMPORT_OK = False


class MtpDummyConfig:
    def __init__(self, use_moe=False):
        self.hidden_size = 64
        self.rms_norm_eps = 1e-6
        self.intermediate_size = 128
        self.mtp_num_hidden_layers = 1
        self.num_experts = 4 if use_moe else 0
        self.num_experts_per_tok = 1
        self.moe_intermediate_size = 128
        self.shared_expert_intermediate_size = 64
        self.hidden_act = "silu"


@unittest.skipUnless(_MTP_IMPORT_OK, "Qwen3.5 MTP modeling dependencies are not available for import")
class TestQwen3_5MultiTokenPredictor(unittest.TestCase):
    """测试Qwen3_5MultiTokenPredictor"""

    def test_forward_with_inputs_embeds_when_called_then_return_hidden_states(self):
        """正常：提供inputs_embeds时应返回hidden_states"""
        config = MtpDummyConfig()
        predictor = Qwen3_5MultiTokenPredictor(config)
        hidden = torch.randn(2, 4, 64)
        embeds = torch.randn(2, 4, 64)

        out = predictor(hidden_states=hidden, inputs_embeds=embeds)

        self.assertEqual(out.shape, hidden.shape)

    def test_forward_without_inputs_embeds_when_called_then_raise_value_error(self):
        """异常：缺少inputs_embeds时应抛出ValueError"""
        config = MtpDummyConfig()
        predictor = Qwen3_5MultiTokenPredictor(config)

        with self.assertRaises(ValueError):
            predictor(hidden_states=torch.randn(1, 4, 64))

    def test_forward_with_moe_config_when_called_then_use_moe_mlp(self):
        """边界：MoE配置应使用Qwen3_5MoeSparseMoeBlockWithMLP"""
        config = MtpDummyConfig(use_moe=True)
        predictor = Qwen3_5MultiTokenPredictor(config)

        from msmodelslim.model.qwen3_5_moe.moe_utils import Qwen3_5MoeSparseMoeBlockWithMLP

        self.assertIsInstance(predictor.layers[0].mlp, Qwen3_5MoeSparseMoeBlockWithMLP)


@unittest.skipUnless(_MTP_IMPORT_OK, "Qwen3.5 MTP modeling dependencies are not available for import")
class TestQwen3_5MtpForCausalLM(unittest.TestCase):
    """测试Qwen3_5MtpForCausalLM"""

    def test_forward_when_called_then_delegate_to_mtp(self):
        """正常：forward应委托给mtp模块"""
        config = MtpDummyConfig()
        model = Qwen3_5MtpForCausalLM(config)
        hidden = torch.randn(1, 4, 64)
        embeds = torch.randn(1, 4, 64)

        with patch.object(model.mtp, "forward", return_value=hidden) as mock_forward:
            out = model(hidden_states=hidden, inputs_embeds=embeds)

        mock_forward.assert_called_once()
        self.assertIs(out, hidden)

    def test_remap_weight_name_with_mtp_prefix_when_called_then_return_name(self):
        """边界：mtp前缀权重名应直接返回"""
        config = MtpDummyConfig()
        model = Qwen3_5MtpForCausalLM(config)

        result = model._remap_weight_name("mtp.fc.weight")

        self.assertEqual(result, "mtp.fc.weight")

    def test_remap_weight_name_without_mtp_prefix_when_called_then_return_none(self):
        """异常：非mtp前缀权重名应返回None"""
        config = MtpDummyConfig()
        model = Qwen3_5MtpForCausalLM(config)

        result = model._remap_weight_name("model.embed_tokens.weight")

        self.assertIsNone(result)

    def test_load_weights_with_direct_param_when_called_then_copy_tensor(self):
        """正常：形状匹配的参数应被加载"""
        config = MtpDummyConfig()
        model = Qwen3_5MtpForCausalLM(config)
        param_name = "mtp.fc.weight"
        weights = {param_name: model.mtp.fc.weight.detach().clone()}

        loaded = model.load_weights(weights)

        self.assertIn(param_name, loaded)
