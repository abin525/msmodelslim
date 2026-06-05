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
from torch import nn

from msmodelslim.pytorch.llm_ptq.anti_outlier.graph_utils import (
    GraphOpt,
    PatternProcess,
    NormBias,
    LlamaRMSNormBias,
    norm_class_detect,
    class_detect,
    replace_conv1d,
    replace_rmsnorm,
    get_module_name_list,
)


# 辅助Mock类
class MockNorm(nn.Module):
    """模拟Norm层，用于测试NormBias"""

    def __init__(self, hidden_size=64):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states):
        return hidden_states


class MockNormNoWeight(nn.Module):
    """没有weight属性的Norm层，用于测试NormBias异常"""

    def forward(self, hidden_states):
        return hidden_states


class MockConv1d(nn.Module):
    """模拟Conv1d层，weight形状为(out_features, in_features)，与nn.Linear一致"""

    def __init__(self, in_features, out_features, bias_size=None):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_size if bias_size is not None else out_features))

    def forward(self, x):
        return x


class MockRMSNormModule(nn.Module):
    """模拟RMSNorm层，带variance_epsilon属性"""

    def __init__(self, hidden_size=64, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        return x


class MockModelWithRMSNormModule(nn.Module):
    """包含RMSNorm的模型"""

    def __init__(self):
        super().__init__()
        self.norm1 = MockRMSNormModule(64, 1e-6)
        self.linear = nn.Linear(64, 32)

    def forward(self, x):
        return self.linear(self.norm1(x))


class MockModelWithNorm(nn.Module):
    """包含norm层的模型"""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(64)
        self.linear = nn.Linear(64, 32)

    def forward(self, x):
        return self.linear(self.norm1(x))


class MockModelWithRMSNorm(nn.Module):
    """包含RMSNorm属性的模型"""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(64))
        self.variance_epsilon = 1e-6

    def forward(self, x):
        return x


class TestGraphOpt(unittest.TestCase):
    """GraphOpt测试类"""

    def test_set_module_given_simple_path_when_called_then_replaces_module(self):
        """测试简单路径设置模块"""
        model = nn.Sequential(nn.Linear(10, 20))
        new_linear = nn.Linear(10, 30)
        GraphOpt.set_module(model, "0", new_linear)
        self.assertEqual(model[0].out_features, 30)

    def test_set_module_given_nested_path_when_called_then_replaces_module(self):
        """测试嵌套路径设置模块"""
        model = nn.ModuleDict({"sub": nn.Linear(10, 20)})
        new_linear = nn.Linear(10, 30)
        GraphOpt.set_module(model, "sub", new_linear)
        self.assertEqual(model.sub.out_features, 30)


class TestPatternProcessGetAttnName(unittest.TestCase):
    """PatternProcess.get_attn_name测试类"""

    def test_get_attn_name_given_single_name_when_called_then_returns_parent(self):
        """测试单个qkv名称返回父路径"""
        qkv_name = ["model.layers.0.self_attn.qkv_proj"]
        result = PatternProcess.get_attn_name(qkv_name)
        self.assertEqual(result, "model.layers.0.self_attn")

    def test_get_attn_name_given_three_names_when_called_then_returns_common_prefix(self):
        """测试三个qkv名称返回公共前缀"""
        qkv_name = [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
        ]
        result = PatternProcess.get_attn_name(qkv_name)
        self.assertEqual(result, "model.layers.0.self_attn")

    def test_get_attn_name_given_two_names_when_called_then_raises_value_error(self):
        """测试两个qkv名称抛出ValueError"""
        qkv_name = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"]
        with self.assertRaises(ValueError) as cm:
            PatternProcess.get_attn_name(qkv_name)
        self.assertIn("length of qkv_name", str(cm.exception))


class TestPatternProcessGetModuleName(unittest.TestCase):
    """PatternProcess.get_module_by_name测试类"""

    def test_get_module_by_name_given_valid_path_when_called_then_returns_module(self):
        """测试有效路径返回模块"""
        model = nn.Sequential(nn.Linear(10, 20))
        result = PatternProcess.get_module_by_name(model, "0")
        self.assertIsInstance(result, nn.Linear)

    def test_get_module_by_name_given_none_when_called_then_returns_none(self):
        """测试None输入返回None"""
        model = nn.Sequential(nn.Linear(10, 20))
        result = PatternProcess.get_module_by_name(model, None)
        self.assertIsNone(result)

    def test_get_module_by_name_given_invalid_path_when_called_then_returns_none(self):
        """测试无效路径返回None"""
        model = nn.Sequential(nn.Linear(10, 20))
        result = PatternProcess.get_module_by_name(model, "nonexistent")
        self.assertIsNone(result)


class TestPatternProcessGetQkvName(unittest.TestCase):
    """PatternProcess.get_qkv_name测试类"""

    def test_get_qkv_name_given_single_attn_list_when_called_then_returns_qkv_names(self):
        """测试单个注意力列表返回qkv名称"""
        attn_list = [
            ["model.layers.0.self_attn.qkv_proj"],
        ]
        result = PatternProcess.get_qkv_name(attn_list)
        self.assertEqual(result, ["qkv_proj"])

    def test_get_qkv_name_given_three_qkv_attn_list_when_called_then_returns_qkv_names(self):
        """测试三个qkv注意力列表返回qkv名称"""
        attn_list = [
            [
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.k_proj",
                "model.layers.0.self_attn.v_proj",
            ],
        ]
        result = PatternProcess.get_qkv_name(attn_list)
        self.assertIn("q_proj", result)
        self.assertIn("k_proj", result)
        self.assertIn("v_proj", result)

    def test_get_qkv_name_given_none_element_in_list_when_called_then_raises_type_error(self):
        """测试列表中含None元素时抛出TypeError"""
        attn_list = [None]
        with self.assertRaises(TypeError):
            PatternProcess.get_qkv_name(attn_list)


class TestNormBias(unittest.TestCase):
    """NormBias测试类"""

    def test_init_given_valid_module_when_constructed_then_copies_weight(self):
        """测试有效模块构造时复制weight"""
        norm = MockNorm(hidden_size=64)
        wrapped = NormBias(norm)
        self.assertTrue(hasattr(wrapped, "weight"))
        self.assertTrue(hasattr(wrapped, "bias"))
        self.assertEqual(wrapped.weight.shape, (64,))
        self.assertEqual(wrapped.bias.shape, (64,))
        self.assertTrue(torch.all(wrapped.bias == 0))

    def test_init_given_module_without_weight_when_constructed_then_raises_attribute_error(self):
        """测试没有weight的模块抛出AttributeError"""
        norm = MockNormNoWeight()
        with self.assertRaises(AttributeError) as cm:
            NormBias(norm)
        self.assertIn("don't have weight", str(cm.exception))

    def test_forward_given_valid_input_when_called_then_returns_output_with_bias(self):
        """测试前向传播输出包含bias"""
        norm = MockNorm(hidden_size=4)
        wrapped = NormBias(norm)
        x = torch.randn(2, 4)
        output = wrapped(x)
        self.assertEqual(output.shape, x.shape)

    def test_forward_given_zero_bias_when_called_then_output_equals_norm_output(self):
        """测试零bias时输出等于norm输出"""
        hidden_size = 4
        norm = MockNorm(hidden_size=hidden_size)
        wrapped = NormBias(norm)
        x = torch.randn(2, hidden_size)
        norm_output = norm(x)
        output = wrapped(x)
        self.assertTrue(torch.allclose(output, norm_output, atol=1e-6))


class TestLlamaRMSNormBias(unittest.TestCase):
    """LlamaRMSNormBias测试类"""

    def test_init_given_default_params_when_constructed_then_creates_parameters(self):
        """测试默认参数构造"""
        norm = LlamaRMSNormBias(hidden_size=64)
        self.assertEqual(norm.weight.shape, (64,))
        self.assertEqual(norm.bias.shape, (64,))
        self.assertEqual(norm.variance_epsilon, 1e-6)

    def test_init_given_custom_eps_when_constructed_then_stores_eps(self):
        """测试自定义eps参数"""
        norm = LlamaRMSNormBias(hidden_size=32, eps=1e-5)
        self.assertEqual(norm.variance_epsilon, 1e-5)

    def test_forward_given_float32_input_when_called_then_normalizes_and_applies_bias(self):
        """测试float32输入的前向传播"""
        norm = LlamaRMSNormBias(hidden_size=4)
        x = torch.randn(2, 4)
        output = norm(x)
        self.assertEqual(output.shape, x.shape)

    def test_forward_given_float16_input_when_called_then_preserves_dtype(self):
        """测试float16输入保持数据类型"""
        norm = LlamaRMSNormBias(hidden_size=4)
        norm.weight.data = norm.weight.data.half()
        norm.bias.data = norm.bias.data.half()
        x = torch.randn(2, 4).half()
        output = norm(x)
        self.assertEqual(output.dtype, torch.float16)

    def test_forward_given_bfloat16_input_when_called_then_preserves_dtype(self):
        """测试bfloat16输入保持数据类型"""
        norm = LlamaRMSNormBias(hidden_size=4)
        norm.weight.data = norm.weight.data.bfloat16()
        norm.bias.data = norm.bias.data.bfloat16()
        x = torch.randn(2, 4).bfloat16()
        output = norm(x)
        self.assertEqual(output.dtype, torch.bfloat16)


class TestNormClassDetect(unittest.TestCase):
    """norm_class_detect函数测试类"""

    def test_norm_class_detect_given_model_with_norm_when_called_then_returns_norm_class(self):
        """测试包含norm层的模型返回norm类"""
        model = MockModelWithNorm()
        result = norm_class_detect(model)
        self.assertEqual(len(result), 1)
        self.assertIn("Norm", result[0].__name__)


class TestClassDetect(unittest.TestCase):
    """class_detect函数测试类"""

    def test_class_detect_given_existing_class_when_called_then_returns_class(self):
        """测试存在的类返回类对象"""
        model = MockModelWithNorm()
        result = class_detect(model, "layernorm")
        self.assertIsNotNone(result)

    def test_class_detect_given_nonexistent_class_when_called_then_returns_none(self):
        """测试不存在的类返回None"""
        model = MockModelWithNorm()
        result = class_detect(model, "nonexistent_class")
        self.assertIsNone(result)


class TestReplaceConv1d(unittest.TestCase):
    """replace_conv1d函数测试类"""

    def test_replace_conv1d_given_c_attn_module_when_called_then_replaces_with_linear(self):
        """测试替换c_attn模块"""
        # replace_conv1d创建nn.Linear(weight.size(0), weight.size(1))
        # weight形状(20, 10) -> Linear(20, 10)，bias.size()=10
        conv = MockConv1d(10, 20, bias_size=10)
        model = nn.ModuleDict({"c_attn": conv})
        model = replace_conv1d(model)
        self.assertIsInstance(model["c_attn"], nn.Linear)

    def test_replace_conv1d_given_c_proj_module_when_called_then_replaces_with_linear(self):
        """测试替换c_proj模块"""
        conv = MockConv1d(10, 20, bias_size=10)
        model = nn.ModuleDict({"c_proj": conv})
        model = replace_conv1d(model)
        self.assertIsInstance(model["c_proj"], nn.Linear)

    def test_replace_conv1d_given_c_fc_module_when_called_then_replaces_with_linear(self):
        """测试替换c_fc模块"""
        conv = MockConv1d(10, 20, bias_size=10)
        model = nn.ModuleDict({"c_fc": conv})
        model = replace_conv1d(model)
        self.assertIsInstance(model["c_fc"], nn.Linear)

    def test_replace_conv1d_given_other_module_when_called_then_does_not_replace(self):
        """测试不替换其他模块"""
        model = nn.ModuleDict({"other": nn.Linear(10, 20)})
        original_weight = model["other"].weight.data.clone()
        model = replace_conv1d(model)
        self.assertIsInstance(model["other"], nn.Linear)
        self.assertTrue(torch.equal(model["other"].weight.data, original_weight))


class TestReplaceRmsnorm(unittest.TestCase):
    """replace_rmsnorm函数测试类"""

    def test_replace_rmsnorm_given_rmsnorm_module_when_called_then_replaces_with_layernormbias(self):
        """测试替换RMSNorm模块为LlamaRMSNormBias"""
        model = MockModelWithRMSNormModule()
        model = replace_rmsnorm(model)
        self.assertIsInstance(model.norm1, LlamaRMSNormBias)


class TestGetModuleNameList(unittest.TestCase):
    """get_module_name_list函数测试类"""

    def test_get_module_name_list_given_llama_type_when_called_then_calls_llama_patterns(self):
        """测试Llama类型调用llama模式"""
        dag = MagicMock()
        dag.get_llama_mhsa_ln_pattern.return_value = (["qkv"], ["proj"], ["ln"])
        dag.get_llama_ffn_ln_pattern.return_value = (["ffn"], ["ffn_ln"])
        result = get_module_name_list(dag, "Llama")
        self.assertEqual(len(result), 5)
        dag.get_llama_mhsa_ln_pattern.assert_called_once()

    def test_get_module_name_list_given_other_type_when_called_then_calls_general_patterns(self):
        """测试非Llama类型调用通用模式"""
        dag = MagicMock()
        dag.get_mhsa_ln_pattern.return_value = (["qkv"], ["proj"], ["ln"])
        dag.get_ffn_ln_pattern.return_value = (["ffn"], ["ffn_ln"])
        result = get_module_name_list(dag, "Qwen")
        self.assertEqual(len(result), 5)
        dag.get_mhsa_ln_pattern.assert_called_once()


if __name__ == '__main__':
    unittest.main()
