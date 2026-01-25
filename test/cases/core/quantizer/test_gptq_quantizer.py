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

"""
GPTQ量化器单元测试
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import torch
import numpy as np

from msmodelslim.ir import qir
from msmodelslim.ir.api import quantize, fake_quantize, calculate_qparam
from msmodelslim.ir.qal import QStorage, QDType, QScope, QScheme, QParam
from msmodelslim.core.quantizer.base import AutoWeightQuantizer, QConfig

# 导入要测试的类
from msmodelslim.core.quantizer.impl.gptq import (
    WeightPerChannelGPTQ,
    WeightPerGroupGPTQ,
    PERCDAMP_KEY,
    PERCDAMP_DEFAULT,
    BLOCK_SIZE_KEY,
    BLOCK_SIZE_DEFAULT,
    GROUP_SIZE_KEY,
    GROUP_SIZE_DEFAULT,
)


class TestGPTQQuantizerBase(unittest.TestCase):
    """GPTQ量化器基础测试类"""
    
    def setUp(self):
        """测试前准备"""
        # 创建模拟权重
        self.weight_tensor = torch.randn(512, 1024)  # [out_features, in_features]
        self.weight_storage = Mock(spec=QStorage)
        self.weight_storage.value = self.weight_tensor
        self.weight_storage.same_like = Mock(return_value=self.weight_storage)
        
        # 创建模拟偏置
        self.bias = torch.randn(512)
        
        # 创建模拟激活值
        self.batch_size = 8
        self.seq_len = 128
        self.activation = torch.randn(self.batch_size, self.seq_len, 1024)  # [batch, seq_len, in_features]


class TestWeightPerChannelGPTQ(TestGPTQQuantizerBase):
    """WeightPerChannelGPTQ测试"""
    
    def test_initialization(self):
        """测试初始化"""
        config = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        
        # 验证配置
        self.assertEqual(quantizer.config.dtype, "int8")
        self.assertEqual(quantizer.config.scope, "per_channel")
        self.assertTrue(quantizer.config.symmetric)
        
        # 验证默认参数
        self.assertEqual(quantizer.percdamp, PERCDAMP_DEFAULT)
        self.assertEqual(quantizer.block_size, BLOCK_SIZE_DEFAULT)
        
    def test_initialization_with_ext_params(self):
        """测试带额外参数的初始化"""
        custom_percdamp = 0.02
        custom_block_size = 256
        
        config = QConfig(
            dtype="int4",
            scope="per_channel",
            symmetric=False,
            ext={
                PERCDAMP_KEY: custom_percdamp,
                BLOCK_SIZE_KEY: custom_block_size
            }
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        
        # 验证自定义参数
        self.assertEqual(quantizer.percdamp, custom_percdamp)
        self.assertEqual(quantizer.block_size, custom_block_size)
        
    def test_is_data_free(self):
        """测试is_data_free方法"""
        config = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        
        # GPTQ需要激活数据，应返回False
        self.assertFalse(quantizer.is_data_free())
        
    def test_init_weight(self):
        """测试权重初始化"""
        config = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 验证权重和偏置已正确设置
        self.assertIs(quantizer.weight, self.weight_storage)
        self.assertIs(quantizer.bias, self.bias)
        
    def test_forward_without_activation(self):
        """测试无激活值的前向传播"""
        config = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 调用forward方法，无激活值
        result = quantizer.forward()
        
        # 应返回原始权重
        torch.testing.assert_close(result, self.weight_tensor)
        
    def test_forward_with_activation(self):
        """测试带激活值的前向传播"""
        config = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 初始化hessian
        quantizer.hessian = None
        quantizer.nsamples = 0
        
        # 调用forward方法，带激活值
        result = quantizer.forward(self.activation)
        
        # 应返回原始权重
        torch.testing.assert_close(result, self.weight_tensor)
        
        # 验证hessian矩阵已更新
        self.assertIsNotNone(quantizer.hessian)
        self.assertEqual(quantizer.hessian.shape, (1024, 1024))  # [in_features, in_features]
        self.assertGreater(quantizer.nsamples, 0)
        
    def test_forward_multiple_calls(self):
        """测试多次前向传播调用"""
        config = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 第一次调用
        quantizer.forward(self.activation)
        nsamples_first = quantizer.nsamples
        hessian_first = quantizer.hessian.clone()
        
        # 第二次调用
        activation2 = torch.randn(4, 64, 1024)
        quantizer.forward(activation2)
        
        # 验证nsamples增加了
        self.assertGreater(quantizer.nsamples, nsamples_first)
        # 验证hessian更新了（不是同一个对象）
        self.assertFalse(torch.equal(quantizer.hessian, hessian_first))
        
    def test_calculate_w_q_param(self):
        """测试量化参数计算"""
        config = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 模拟观察器
        mock_min = torch.randn(1024) * 0.1 - 0.5
        mock_max = torch.randn(1024) * 0.1 + 0.5
        quantizer.minmax_observer.get_min_max = Mock(return_value=(mock_min, mock_max))
        
        # 计算量化参数
        with patch('msmodelslim.ir.api.calculate_qparam') as mock_calculate_qparam:
            mock_qparam = Mock(spec=QParam)
            mock_calculate_qparam.return_value = mock_qparam
            
            qparam = quantizer.calculate_w_q_param()
            
            # 验证calculate_qparam被调用
            mock_calculate_qparam.assert_called_once()
            
            # 获取调用参数
            call_args = mock_calculate_qparam.call_args
            min_val_arg, max_val_arg = call_args[0][0], call_args[0][1]
            q_dtype_arg = call_args[1]['q_dtype']
            q_scope_arg = call_args[1]['q_scope']
            symmetric_arg = call_args[1]['symmetric']
            
            # 验证参数正确性
            torch.testing.assert_close(min_val_arg, mock_min)
            torch.testing.assert_close(max_val_arg, mock_max)
            self.assertEqual(q_dtype_arg, QDType("int8"))
            self.assertEqual(q_scope_arg, QScope("per_channel"))
            self.assertEqual(symmetric_arg, True)
            
    @patch('msmodelslim.ir.api.quantize')
    @patch('msmodelslim.ir.api.fake_quantize')
    def test_gptq_per_channel_quantize(self, mock_fake_quantize, mock_quantize):
        """测试GPTQ量化过程"""
        config = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 设置hessian
        quantizer.hessian = torch.eye(1024) * 2.0  # 对角矩阵
        quantizer.nsamples = 100
        
        # 模拟量化参数
        mock_qparam = Mock(spec=QParam)
        mock_qparam.ext = {
            "scale": torch.randn(1024),
            "offset": torch.zeros(1024)
        }
        quantizer.calculate_w_q_param = Mock(return_value=mock_qparam)
        
        # 模拟fake_quantize返回
        mock_quantized_storage = Mock(spec=QStorage)
        mock_quantized_storage.value = torch.randn(512, 1024) * 0.1  # 量化后的权重
        mock_fake_quantize.return_value = mock_quantized_storage
        
        # 模拟quantize返回
        mock_final_storage = Mock(spec=QStorage)
        mock_quantize.return_value = mock_final_storage
        
        # 执行量化
        with patch.object(quantizer, 'calculate_hessian') as mock_calc_hessian:
            mock_calc_hessian.return_value = torch.eye(1024) * 0.5
            
            w_q_storage, w_q_param = quantizer.gptq_per_channel_quantize()
            
            # 验证返回结果
            self.assertIs(w_q_storage, mock_final_storage)
            self.assertIs(w_q_param, mock_qparam)
            
            # 验证quantize被调用
            mock_quantize.assert_called_once()
            
    def test_get_q_storage_and_q_param(self):
        """测试获取量化存储和参数"""
        config = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerChannelGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 模拟gptq_per_channel_quantize
        mock_storage = Mock(spec=QStorage)
        mock_param = Mock(spec=QParam)
        quantizer.gptq_per_channel_quantize = Mock(return_value=(mock_storage, mock_param))
        
        # 第一次调用get_q_storage
        result_storage = quantizer.get_q_storage()
        self.assertIs(result_storage, mock_storage)
        
        # 第一次调用get_q_param
        result_param = quantizer.get_q_param()
        self.assertIs(result_param, mock_param)
        
        # gptq_per_channel_quantize应该只被调用一次
        quantizer.gptq_per_channel_quantize.assert_called_once()
        
        # 第二次调用应该返回缓存的结果
        result_storage2 = quantizer.get_q_storage()
        result_param2 = quantizer.get_q_param()
        
        self.assertIs(result_storage2, mock_storage)
        self.assertIs(result_param2, mock_param)
        
        # gptq_per_channel_quantize仍然只被调用了一次
        self.assertEqual(quantizer.gptq_per_channel_quantize.call_count, 1)


class TestWeightPerGroupGPTQ(TestGPTQQuantizerBase):
    """WeightPerGroupGPTQ测试"""
    
    def test_initialization(self):
        """测试初始化"""
        config = QConfig(
            dtype="int8",
            scope="per_group",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerGroupGPTQ(config)
        
        # 验证配置
        self.assertEqual(quantizer.config.dtype, "int8")
        self.assertEqual(quantizer.config.scope, "per_group")
        self.assertTrue(quantizer.config.symmetric)
        
        # 验证默认参数
        self.assertEqual(quantizer.percdamp, PERCDAMP_DEFAULT)
        self.assertEqual(quantizer.block_size, BLOCK_SIZE_DEFAULT)
        self.assertEqual(quantizer.group_size, GROUP_SIZE_DEFAULT)
        
    def test_initialization_with_ext_params(self):
        """测试带额外参数的初始化"""
        custom_percdamp = 0.02
        custom_block_size = 256
        custom_group_size = 512
        
        config = QConfig(
            dtype="int4",
            scope="per_group",
            symmetric=False,
            ext={
                PERCDAMP_KEY: custom_percdamp,
                BLOCK_SIZE_KEY: custom_block_size,
                GROUP_SIZE_KEY: custom_group_size
            }
        )
        
        quantizer = WeightPerGroupGPTQ(config)
        
        # 验证自定义参数
        self.assertEqual(quantizer.percdamp, custom_percdamp)
        self.assertEqual(quantizer.block_size, custom_block_size)
        self.assertEqual(quantizer.group_size, custom_group_size)
        
    def test_calculate_group_q_param_first_group(self):
        """测试计算第一个分组的量化参数"""
        config = QConfig(
            dtype="int8",
            scope="per_group",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerGroupGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 模拟观察器
        mock_min = torch.randn(256) * 0.1 - 0.5
        mock_max = torch.randn(256) * 0.1 + 0.5
        quantizer.minmax_observer.get_min_max = Mock(return_value=(mock_min, mock_max))
        
        # 测试第一个分组
        with patch('msmodelslim.ir.api.calculate_qparam') as mock_calculate_qparam:
            mock_qparam = Mock(spec=QParam)
            mock_qparam.scheme = Mock()
            mock_qparam.scheme.dtype = QDType("int8")
            mock_qparam.scheme.symmetric = True
            mock_qparam.ext = {
                "scale": torch.randn(256),
                "offset": torch.zeros(256)
            }
            mock_calculate_qparam.return_value = mock_qparam
            
            group_qparam = quantizer.calculate_group_q_param(self.weight_tensor, 0)
            
            # 验证calculate_qparam被调用
            mock_calculate_qparam.assert_called_once()
            
            # 验证分组参数被添加
            self.assertIsNotNone(quantizer.w_q_param)
            self.assertIn("scale", quantizer.w_q_param.ext)
            self.assertIn("offset", quantizer.w_q_param.ext)
            self.assertEqual(quantizer.w_q_param.scheme.scope, QScope.PER_GROUP)
            
    def test_calculate_group_q_param_subsequent_group(self):
        """测试计算后续分组的量化参数"""
        config = QConfig(
            dtype="int8",
            scope="per_group",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerGroupGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 先设置一些分组参数
        quantizer.w_q_param = Mock(spec=QParam)
        quantizer.w_q_param.scheme = Mock()
        quantizer.w_q_param.scheme.dtype = QDType("int8")
        quantizer.w_q_param.scheme.scope = QScope.PER_GROUP
        quantizer.w_q_param.scheme.symmetric = True
        quantizer.w_q_param.ext = {
            "scale": torch.randn(512, 4),  # [out_features, num_groups]
            "offset": torch.zeros(512, 4)
        }
        
        # 测试第二个分组（索引256，属于第1组）
        group_idx = 256 // 256  # group_size=256
        group_qparam = quantizer.calculate_group_q_param(self.weight_tensor, 256)
        
        # 验证返回的分组参数
        self.assertEqual(group_qparam.scheme.dtype, QDType("int8"))
        self.assertEqual(group_qparam.scheme.scope, QScope.PER_CHANNEL)  # 分组内部使用PER_CHANNEL
        self.assertEqual(group_qparam.scheme.symmetric, True)
        
    def test_add_q_param(self):
        """测试添加分组量化参数"""
        config = QConfig(
            dtype="int8",
            scope="per_group",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerGroupGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 创建模拟分组参数
        mock_qparam = Mock(spec=QParam)
        mock_qparam.scheme = Mock()
        mock_qparam.scheme.dtype = QDType("int8")
        mock_qparam.scheme.symmetric = True
        mock_qparam.ext = {
            "scale": torch.randn(512),
            "offset": torch.zeros(512)
        }
        
        # 第一次添加
        quantizer.add_q_param(mock_qparam)
        
        # 验证参数已创建
        self.assertIsNotNone(quantizer.w_q_param)
        self.assertEqual(quantizer.w_q_param.scheme.scope, QScope.PER_GROUP)
        self.assertEqual(quantizer.w_q_param.ext["scale"].shape, (512, 1))
        self.assertEqual(quantizer.w_q_param.ext["offset"].shape, (512, 1))
        
        # 第二次添加
        mock_qparam2 = Mock(spec=QParam)
        mock_qparam2.scheme = Mock()
        mock_qparam2.scheme.dtype = QDType("int8")
        mock_qparam2.scheme.symmetric = True
        mock_qparam2.ext = {
            "scale": torch.randn(512) + 0.5,
            "offset": torch.ones(512)
        }
        
        quantizer.add_q_param(mock_qparam2)
        
        # 验证参数已连接
        self.assertEqual(quantizer.w_q_param.ext["scale"].shape, (512, 2))
        self.assertEqual(quantizer.w_q_param.ext["offset"].shape, (512, 2))
        
    def test_get_group_q_param(self):
        """测试获取分组量化参数"""
        config = QConfig(
            dtype="int8",
            scope="per_group",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerGroupGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 设置分组参数
        quantizer.w_q_param = Mock(spec=QParam)
        quantizer.w_q_param.scheme = Mock()
        quantizer.w_q_param.scheme.dtype = QDType("int8")
        quantizer.w_q_param.scheme.scope = QScope.PER_GROUP
        quantizer.w_q_param.scheme.symmetric = True
        
        # 创建模拟scale和offset
        scale = torch.randn(512, 4)
        offset = torch.randn(512, 4)
        quantizer.w_q_param.ext = {
            "scale": scale,
            "offset": offset
        }
        
        # 获取第2组的参数
        group_idx = 2
        group_qparam = quantizer.get_group_q_param(group_idx)
        
        # 验证返回的参数
        self.assertEqual(group_qparam.scheme.dtype, QDType("int8"))
        self.assertEqual(group_qparam.scheme.scope, QScope.PER_GROUP)
        self.assertEqual(group_qparam.scheme.symmetric, True)
        torch.testing.assert_close(group_qparam.ext["scale"], scale[:, group_idx])
        torch.testing.assert_close(group_qparam.ext["offset"], offset[:, group_idx])
        
    @patch('msmodelslim.ir.api.quantize')
    @patch('msmodelslim.ir.api.fake_quantize')
    def test_gptq_per_group_quantize(self, mock_fake_quantize, mock_quantize):
        """测试GPTQ分组量化过程"""
        config = QConfig(
            dtype="int8",
            scope="per_group",
            symmetric=True,
            ext={}
        )
        
        quantizer = WeightPerGroupGPTQ(config)
        quantizer.init_weight(self.weight_storage, self.bias)
        
        # 设置hessian
        quantizer.hessian = torch.eye(1024) * 2.0  # 对角矩阵
        quantizer.nsamples = 100
        
        # 模拟calculate_group_q_param
        mock_group_qparam = Mock(spec=QParam)
        mock_group_qparam.scheme = Mock()
        mock_group_qparam.scheme.dtype = QDType("int8")
        mock_group_qparam.scheme.scope = QScope.PER_CHANNEL
        mock_group_qparam.scheme.symmetric = True
        mock_group_qparam.ext = {
            "scale": torch.randn(512),
            "offset": torch.zeros(512)
        }
        
        quantizer.calculate_group_q_param = Mock(return_value=mock_group_qparam)
        quantizer.add_q_param = Mock()
        
        # 模拟fake_quantize返回
        mock_quantized_storage = Mock(spec=QStorage)
        mock_quantized_storage.value = torch.randn(512, 1) * 0.1  # 量化后的权重
        mock_fake_quantize.return_value = mock_quantized_storage
        
        # 模拟quantize返回
        mock_final_storage = Mock(spec=QStorage)
        mock_quantize.return_value = mock_final_storage
        
        # 执行量化
        with patch.object(quantizer, 'calculate_hessian') as mock_calc_hessian:
            mock_calc_hessian.return_value = torch.eye(1024) * 0.5
            
            w_q_storage, w_q_param = quantizer.gptq_per_group_quantize()
            
            # 验证返回结果
            self.assertIs(w_q_storage, mock_final_storage)
            self.assertIs(w_q_param, quantizer.w_q_param)
            
            # 验证quantize被调用
            mock_quantize.assert_called_once()
            
            # 验证add_q_param被调用
            self.assertGreater(quantizer.add_q_param.call_count, 0)
            
    def test_edge_cases(self):
        """测试边界情况"""
        # 测试小权重矩阵
        small_weight = torch.randn(16, 32)
        small_storage = Mock(spec=QStorage)
        small_storage.value = small_weight
        small_storage.same_like = Mock(return_value=small_storage)
        
        config = QConfig(
            dtype="int4",
            scope="per_group",
            symmetric=False,
            ext={
                "group_size": 8,
                "block_size": 16
            }
        )
        
        quantizer = WeightPerGroupGPTQ(config)
        quantizer.init_weight(small_storage, None)
        
        # 验证初始化正确
        self.assertEqual(quantizer.group_size, 8)
        self.assertEqual(quantizer.block_size, 16)


class TestGPTQHelperFunctions(unittest.TestCase):
    """GPTQ辅助函数测试"""
    
    def test_get_ext_value(self):
        """测试获取扩展配置值"""
        from msmodelslim.core.quantizer.impl.gptq import get_ext_value
        
        # 测试有ext配置的情况
        config = Mock()
        config.ext = {"key1": "value1", "key2": None}
        
        # 存在且非None的值
        result = get_ext_value(config, "key1", "default")
        self.assertEqual(result, "value1")
        
        # 存在但为None的值
        result = get_ext_value(config, "key2", "default")
        self.assertEqual(result, "default")
        
        # 不存在的键
        result = get_ext_value(config, "key3", "default")
        self.assertEqual(result, "default")
        
        # config为None
        result = get_ext_value(None, "key1", "default")
        self.assertEqual(result, "default")
        
        # config.ext为None
        config.ext = None
        result = get_ext_value(config, "key1", "default")
        self.assertEqual(result, "default")
        
    def test_add_batch(self):
        """测试add_batch函数"""
        from msmodelslim.core.quantizer.impl.gptq import add_batch
        
        # 创建模拟对象
        mock_self = Mock()
        mock_self.hessian = None
        mock_self.nsamples = 0
        
        # 测试3D输入
        input_3d = torch.randn(2, 3, 4)
        
        with patch.object(torch, 'zeros') as mock_zeros:
            mock_hessian = torch.zeros(4, 4)
            mock_zeros.return_value = mock_hessian
            
            add_batch(mock_self, input_3d)
            
            # 验证hessian初始化
            mock_zeros.assert_called_once_with((4, 4), device=input_3d.device)
            self.assertIs(mock_self.hessian, mock_hessian)
            
            # 验证nsamples更新
            self.assertEqual(mock_self.nsamples, 6)  # 2*3=6
        
        # 测试2D输入
        mock_self.hessian = torch.eye(4) * 0.5
        mock_self.nsamples = 10
        
        input_2d = torch.randn(5, 4)
        original_hessian = mock_self.hessian.clone()
        
        add_batch(mock_self, input_2d)
        
        # 验证nsamples更新
        self.assertEqual(mock_self.nsamples, 15)  # 10+5=15
        
        # 验证hessian更新（形状不变）
        self.assertEqual(mock_self.hessian.shape, (4, 4))
        # hessian应该被修改了
        self.assertFalse(torch.equal(mock_self.hessian, original_hessian))
        
    def test_calculate_hessian(self):
        """测试calculate_hessian函数"""
        from msmodelslim.core.quantizer.impl.gptq import calculate_hessian
        
        # 创建模拟对象
        mock_self = Mock()
        mock_self.hessian = torch.eye(4) * 2.0
        mock_self.percdamp = 0.01
        
        # 创建权重张量
        weight_tensor = torch.randn(3, 4)
        
        # 模拟对角线有零值
        mock_self.hessian[2, 2] = 0
        
        with patch('torch.linalg.cholesky') as mock_cholesky, \
             patch('torch.cholesky_inverse') as mock_cholesky_inverse:
            
            # 设置模拟返回值
            mock_cholesky.return_value = torch.eye(4) * 1.414
            mock_cholesky_inverse.return_value = torch.eye(4) * 0.5
            
            Hinv = calculate_hessian(mock_self, weight_tensor)
            
            # 验证死列被处理
            self.assertEqual(weight_tensor[2, 2], 0)  # 第2列应该被置零
            
            # 验证函数被调用
            mock_cholesky.assert_called()
            mock_cholesky_inverse.assert_called()
            
            # 验证返回值形状
            self.assertEqual(Hinv.shape, (4, 4))
            
        # 测试NPU设备路径
        mock_self.hessian = torch.eye(4) * 2.0
        mock_self.hessian.device = "npu:0"
        mock_self.percdamp = 0.01
        
        # 创建NPU设备上的权重
        weight_tensor_npu = torch.randn(3, 4)
        
        # 模拟to方法
        with patch.object(torch.Tensor, 'to') as mock_to:
            mock_to.side_effect = lambda device: torch.eye(4) * 2.0 if device == "cpu" else weight_tensor_npu
            
            with patch('torch.linalg.cholesky') as mock_cholesky, \
                 patch('torch.cholesky_inverse') as mock_cholesky_inverse:
                
                mock_cholesky.return_value = torch.eye(4) * 1.414
                mock_cholesky_inverse.return_value = torch.eye(4) * 0.5
                
                Hinv = calculate_hessian(mock_self, weight_tensor_npu)
                
                # 验证设备转换
                mock_to.assert_any_call("cpu")
                mock_to.assert_any_call(weight_tensor_npu.device)
                
                # 验证返回值形状
                self.assertEqual(Hinv.shape, (4, 4))


class TestGPTQIntegration(unittest.TestCase):
    """GPTQ集成测试"""
    
    def test_registration(self):
        """测试量化器注册"""
        # 验证WeightPerChannelGPTQ已注册
        from msmodelslim.ir.qal import QABCRegistry
        
        # 测试int8_per_channel_sym
        quantizer_class = QABCRegistry.get_abc(
            (qir.int8_per_channel_sym, "gptq"),
            AutoWeightQuantizer
        )
        self.assertEqual(quantizer_class, WeightPerChannelGPTQ)
        
        # 测试int4_per_group_asym
        quantizer_class = QABCRegistry.get_abc(
            (qir.int4_per_group_asym, "gptq"),
            AutoWeightQuantizer
        )
        self.assertEqual(quantizer_class, WeightPerGroupGPTQ)
        
    def test_quantization_symmetry(self):
        """测试对称和非对称量化"""
        # 测试对称量化
        config_sym = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer_sym = WeightPerChannelGPTQ(config_sym)
        self.assertTrue(quantizer_sym.config.symmetric)
        
        # 测试非对称量化
        config_asym = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=False,
            ext={}
        )
        
        quantizer_asym = WeightPerChannelGPTQ(config_asym)
        self.assertFalse(quantizer_asym.config.symmetric)
        
    def test_different_dtypes(self):
        """测试不同数据类型"""
        # 测试int8
        config_int8 = QConfig(
            dtype="int8",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer_int8 = WeightPerChannelGPTQ(config_int8)
        self.assertEqual(quantizer_int8.config.dtype, "int8")
        
        # 测试int4
        config_int4 = QConfig(
            dtype="int4",
            scope="per_channel",
            symmetric=True,
            ext={}
        )
        
        quantizer_int4 = WeightPerChannelGPTQ(config_int4)
        self.assertEqual(quantizer_int4.config.dtype, "int4")


def run_tests():
    """运行所有测试"""
    # 创建测试套件
    loader = unittest.TestLoader()
    
    # 添加测试类
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestWeightPerChannelGPTQ))
    suite.addTests(loader.loadTestsFromTestCase(TestWeightPerGroupGPTQ))
    suite.addTests(loader.loadTestsFromTestCase(TestGPTQHelperFunctions))
    suite.addTests(loader.loadTestsFromTestCase(TestGPTQIntegration))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    run_tests()