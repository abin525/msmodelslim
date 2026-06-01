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
from unittest.mock import patch, MagicMock

import torch
import torch.nn as nn

from msmodelslim.ir.int8_activation_static import INT8FakeQuantActivationPerHead
from msmodelslim.ir.qal import QParam, QScheme, QScope, QDType
from msmodelslim.ir.const import int8_per_head_sym


class TestINT8FakeQuantActivationPerHead(unittest.TestCase):
    """测试 INT8FakeQuantActivationPerHead 类"""

    def setUp(self):
        """设置测试环境，构造一个包含合法 scale 的 QParam"""
        self.scale = torch.rand(4, dtype=torch.float32)  # num_heads = 4
        ext = {"scale": self.scale}
        self.q_param = QParam(scheme=int8_per_head_sym, ext=ext)

    # ---------- 初始化测试 ----------
    def test_init_stores_scheme_and_scale_correctly(self):
        """初始化后，x_q_scheme 和 input_scale 被正确保存"""
        module = INT8FakeQuantActivationPerHead(self.q_param)
        self.assertEqual(module.x_q_scheme, int8_per_head_sym)
        self.assertTrue(torch.equal(module.input_scale.data, self.scale))
        self.assertIsInstance(module.input_scale, nn.Parameter)
        self.assertFalse(module.input_scale.requires_grad)

    def test_init_missing_scale_raises_attribute_error_when_ext_is_none(self):
        """ext 为 None 时，ext.get('scale') 抛出 AttributeError"""
        bad_param = QParam(scheme=int8_per_head_sym)  # ext 默认为 None
        with self.assertRaises(AttributeError):
            INT8FakeQuantActivationPerHead(bad_param)

    # ---------- forward 测试 ----------
    def _make_input(self, batch=2, num_heads=4, seq_len=10, head_dim=16,
                    dtype=torch.float32, requires_grad=False):
        return torch.randn(batch, num_heads, seq_len, head_dim,
                           dtype=dtype, requires_grad=requires_grad)

    def _get_expected_x_2d(self, x):
        """返回 forward 内部 fake_quantize 接收的 2D 张量。
        形状: (batch * seq_len * head_dim, num_heads)"""
        return x.movedim(1, -1).reshape(-1, x.shape[1])  # last_dim = num_heads

    @patch("msmodelslim.ir.int8_activation_static.fake_quantize")
    def test_forward_calls_fake_quantize_with_per_head_scheme(self, mock_fq):
        """forward 调用 fake_quantize，内部转换为 per-channel 量化最后一维（num_heads）"""
        module = INT8FakeQuantActivationPerHead(self.q_param)
        x = self._make_input(batch=2, num_heads=4, seq_len=10, head_dim=16)

        expected_x_2d = self._get_expected_x_2d(x)
        fake_result = MagicMock()
        fake_result.value = torch.rand_like(expected_x_2d)
        mock_fq.return_value = fake_result

        out = module(x)

        mock_fq.assert_called_once()
        call_args = mock_fq.call_args[0]
        q_storage = call_args[0]
        called_q_param = call_args[1]

        # 检查输入张量是否正确
        self.assertEqual(q_storage.value.shape, expected_x_2d.shape,
                         "QStorage.value shape mismatch")
        self.assertTrue(torch.allclose(q_storage.value, expected_x_2d),
                        "QStorage.value should be the reshaped input")

        # 检查 QParam 的量化方案：per-channel 对称，dtype 为 INT8
        self.assertIsInstance(called_q_param, QParam)
        scheme = called_q_param.scheme
        self.assertEqual(scheme.scope, QScope.PER_CHANNEL)
        self.assertEqual(scheme.dtype, QDType.INT8)  # INT8 量化
        self.assertTrue(scheme.symmetric)
        self.assertTrue(torch.equal(called_q_param.ext["scale"], self.scale),
                        "ext['scale'] should be the original input_scale")

    @patch("msmodelslim.ir.int8_activation_static.fake_quantize")
    def test_forward_output_shape_matches_input(self, mock_fq):
        """forward 输出的形状与输入完全相同"""
        module = INT8FakeQuantActivationPerHead(self.q_param)
        for shape in [(2, 4, 10, 16), (1, 1, 1, 8), (4, 8, 32, 64)]:
            x = torch.randn(*shape)
            x_2d = self._get_expected_x_2d(x)
            def side_effect(_, __):
                mock_value = MagicMock()
                mock_value.value = torch.rand_like(x_2d)
                return mock_value
            mock_fq.side_effect = side_effect
            out = module(x)
            self.assertEqual(out.shape, x.shape, f"shape mismatch for input {shape}")

    @patch("msmodelslim.ir.int8_activation_static.fake_quantize")
    def test_forward_preserves_dtype(self, mock_fq):
        """forward 输出的 dtype 应与输入相同"""
        module = INT8FakeQuantActivationPerHead(self.q_param)
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            x = self._make_input(dtype=dtype)
            x_2d = self._get_expected_x_2d(x)
            def side_effect(_, __):
                mock_value = MagicMock()
                mock_value.value = torch.rand_like(x_2d)
                return mock_value
            mock_fq.side_effect = side_effect
            out = module(x)
            self.assertEqual(out.dtype, dtype)

    @patch("msmodelslim.ir.int8_activation_static.fake_quantize")
    def test_forward_output_does_not_require_grad(self, mock_fq):
        """量化后输出不应带梯度"""
        module = INT8FakeQuantActivationPerHead(self.q_param)
        x = self._make_input(requires_grad=True)
        x_2d = self._get_expected_x_2d(x)
        def side_effect(_, __):
            mock_value = MagicMock()
            mock_value.value = torch.rand_like(x_2d)
            return mock_value
        mock_fq.side_effect = side_effect
        out = module(x)
        self.assertFalse(out.requires_grad)

    @patch("msmodelslim.ir.int8_activation_static.fake_quantize")
    def test_forward_handles_negative_values(self, mock_fq):
        """输入包含负值时不应报错"""
        module = INT8FakeQuantActivationPerHead(self.q_param)
        x = -torch.abs(self._make_input())  # 所有值均为负
        x_2d = self._get_expected_x_2d(x)
        def side_effect(_, __):
            mock_value = MagicMock()
            mock_value.value = torch.rand_like(x_2d)
            return mock_value
        mock_fq.side_effect = side_effect
        out = module(x)
        self.assertEqual(out.shape, x.shape)

    @patch("msmodelslim.ir.int8_activation_static.fake_quantize")
    def test_forward_quantization_alters_values(self, mock_fq):
        """简单验证量化前后数值发生变化（mock 返回明显不同的值）"""
        module = INT8FakeQuantActivationPerHead(self.q_param)
        x = self._make_input()
        x_2d_orig = self._get_expected_x_2d(x)
        def side_effect(_, __):
            mock_value = MagicMock()
            mock_value.value = x_2d_orig + 100.0
            return mock_value
        mock_fq.side_effect = side_effect
        out = module(x)
        self.assertFalse(torch.allclose(out, x),
                         "Quantized output should differ from input")

    # ---------- 边界与属性测试 ----------
    @patch("msmodelslim.ir.int8_activation_static.fake_quantize")
    def test_forward_single_head(self, mock_fq):
        """单 head 输入应正常工作"""
        scale_single = torch.rand(1)
        ext = {"scale": scale_single}
        q_param = QParam(scheme=int8_per_head_sym, ext=ext)
        module = INT8FakeQuantActivationPerHead(q_param)
        x = torch.randn(2, 1, 10, 16)  # num_heads=1
        x_2d = self._get_expected_x_2d(x)
        def side_effect(_, __):
            mock_value = MagicMock()
            mock_value.value = torch.rand_like(x_2d)
            return mock_value
        mock_fq.side_effect = side_effect
        out = module(x)
        self.assertEqual(out.shape, x.shape)

    def test_scheme_property_consistency(self):
        """验证 x_q_scheme 属性的各字段"""
        module = INT8FakeQuantActivationPerHead(self.q_param)
        scheme = module.x_q_scheme
        self.assertEqual(scheme, int8_per_head_sym)
        self.assertEqual(scheme.scope, QScope.PER_HEAD)
        self.assertEqual(scheme.dtype, QDType.INT8)
        self.assertTrue(scheme.symmetric)

    def test_scale_is_parameter_without_grad(self):
        """input_scale 应为 nn.Parameter 且 requires_grad=False"""
        module = INT8FakeQuantActivationPerHead(self.q_param)
        self.assertIsInstance(module.input_scale, nn.Parameter)
        self.assertFalse(module.input_scale.requires_grad)


if __name__ == '__main__':
    unittest.main()