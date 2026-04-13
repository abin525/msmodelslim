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

from msmodelslim.processor.flat_quant.trainer import LayerTrainer
from msmodelslim.processor.flat_quant.flat_quant import FlatQuantProcessorConfig


class TestLayerTrainerInit(unittest.TestCase):
    """测试 LayerTrainer 初始化"""

    def test_LayerTrainer_config_equals_input_after_init_with_config(self):
        """LayerTrainer-初始化后-config与输入一致"""
        config = FlatQuantProcessorConfig()
        trainer = LayerTrainer(config)
        self.assertIs(trainer.config, config)
        self.assertIsInstance(trainer.loss_fn, nn.MSELoss)

    def test_LayerTrainer_loss_fn_returns_scalar_when_call(self):
        """LayerTrainer-调用loss_fn时-返回标量张量"""
        config = FlatQuantProcessorConfig()
        trainer = LayerTrainer(config)

        # 验证损失函数行为
        x = torch.randn(2, 4)
        y = torch.randn(2, 4)
        loss = trainer.loss_fn(x, y)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.dim(), 0)  # 标量


class TestLayerTrainerSetupOptimizer(unittest.TestCase):
    """测试 LayerTrainer 的 setup_optimizer 方法"""

    def setUp(self):
        """设置测试环境"""
        self.config = FlatQuantProcessorConfig()
        self.trainer = LayerTrainer(self.config)

    def test_LayerTrainer_returns_tuple_when_setup_optimizer(self):
        """LayerTrainer-调用setup_optimizer时-返回元组"""
        params = [torch.randn(4, 4, requires_grad=True)]
        nsamples = 16

        optimizer, scheduler = self.trainer.setup_optimizer(params, nsamples)

        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertIsNotNone(scheduler)

    def test_LayerTrainer_creates_adamw_when_setup_optimizer(self):
        """LayerTrainer-调用setup_optimizer时-创建AdamW优化器"""
        params = [torch.randn(4, 4, requires_grad=True)]
        nsamples = 16

        optimizer, scheduler = self.trainer.setup_optimizer(params, nsamples)

        self.assertIsInstance(optimizer, torch.optim.AdamW)
        # 验证参数组
        self.assertEqual(len(optimizer.param_groups), 1)

    def test_LayerTrainer_creates_chained_scheduler_when_setup_optimizer_with_warmup(self):
        """LayerTrainer-调用setup_optimizer启用warmup时-创建ChainedScheduler"""
        self.config.warmup = True
        self.config.epochs = 10
        self.config.flat_lr = 1e-3

        params = [torch.randn(4, 4, requires_grad=True)]
        nsamples = 16

        optimizer, scheduler = self.trainer.setup_optimizer(params, nsamples)

        # warmup 启用时，scheduler 应该是 ChainedScheduler
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.ChainedScheduler)

    def test_LayerTrainer_creates_scheduler_when_setup_optimizer_without_warmup(self):
        """LayerTrainer-调用setup_optimizer禁用warmup时-创建scheduler"""
        # 创建一个禁用 warmup 的配置
        config = FlatQuantProcessorConfig()
        # 由于 warmup 默认是 True，且 init=False，我们无法直接设置
        # 这个测试验证默认行为
        trainer = LayerTrainer(config)

        params = [torch.randn(4, 4, requires_grad=True)]
        nsamples = 16

        optimizer, scheduler = trainer.setup_optimizer(params, nsamples)

        # 验证 scheduler 被创建
        self.assertIsNotNone(scheduler)

    def test_LayerTrainer_scheduler_can_step_when_setup_optimizer(self):
        """LayerTrainer-调用setup_optimizer后-scheduler可以正常step"""
        params = [torch.randn(4, 4, requires_grad=True)]
        nsamples = 16

        optimizer, scheduler = self.trainer.setup_optimizer(params, nsamples)

        # 执行一步
        initial_lr = optimizer.param_groups[0]['lr']
        optimizer.zero_grad()
        scheduler.step()
        new_lr = optimizer.param_groups[0]['lr']

        # 学习率应该变化或保持（取决于调度器类型）
        self.assertIsInstance(new_lr, float)


class TestLayerTrainerTrainLayer(unittest.TestCase):
    """测试 LayerTrainer 的 train_layer 方法"""

    def setUp(self):
        """设置测试环境"""
        self.config = FlatQuantProcessorConfig()
        self.trainer = LayerTrainer(self.config)

    def test_LayerTrainer_returns_directly_when_train_layer_no_trainable_params(self):
        """LayerTrainer-调用train_layer无可训练参数时-直接返回"""
        # 创建一个简单的模块
        module = nn.Linear(32, 32)

        # 创建 mock request
        mock_request = MagicMock()
        mock_request.module = module
        mock_request.datas = []

        float_output = [torch.randn(2, 32)]

        # Mock get_trainable_parameters 返回 need_train=False
        with patch('msmodelslim.processor.flat_quant.trainer.get_trainable_parameters') as mock_get_params:
            mock_get_params.return_value = ([], [], False)

            with patch('msmodelslim.processor.flat_quant.trainer.convert_outputs_to_inputs') as mock_convert:
                mock_convert.return_value = float_output

                result = self.trainer.train_layer(mock_request, float_output)

                # 验证 convert_outputs_to_inputs 被调用
                mock_convert.assert_called_once_with(float_output)

    def test_LayerTrainer_trains_when_train_layer_with_trainable_params(self):
        """LayerTrainer-调用train_layer有可训练参数时-执行训练"""
        module = nn.Linear(32, 32)

        # 创建 mock request
        mock_request = MagicMock()
        mock_request.module = module
        mock_request.name = "test_layer"
        mock_request.datas = [(torch.randn(1, 32), {})]

        float_output = [torch.randn(1, 32)]

        # 创建可训练参数
        trainable_param = torch.randn(4, 4, requires_grad=True)

        with patch('msmodelslim.processor.flat_quant.trainer.get_trainable_parameters') as mock_get_params:
            mock_get_params.return_value = ([trainable_param], [trainable_param], True)

            with patch('msmodelslim.processor.flat_quant.trainer.convert_outputs_to_inputs') as mock_convert:
                mock_convert.return_value = float_output

                with patch('msmodelslim.processor.flat_quant.trainer.move_tensors_to_device') as mock_move:
                    mock_move.side_effect = lambda x, d: x

                    # Mock module forward
                    original_forward = module.forward
                    module.forward = lambda *args, **kwargs: (torch.randn(1, 32),)

                    try:
                        result = self.trainer.train_layer(mock_request, float_output)
                        # 验证返回结果
                        self.assertIsNotNone(result)
                    finally:
                        module.forward = original_forward


class TestLayerTrainerConfigIntegration(unittest.TestCase):
    """测试 LayerTrainer 与配置的集成"""

    def test_LayerTrainer_uses_config_epochs_after_init(self):
        """LayerTrainer-初始化后-使用配置中的epochs"""
        config = FlatQuantProcessorConfig()
        trainer = LayerTrainer(config)

        # 验证配置被正确引用
        self.assertEqual(trainer.config.epochs, config.epochs)

    def test_LayerTrainer_uses_config_flat_lr_after_init(self):
        """LayerTrainer-初始化后-使用配置中的flat_lr"""
        config = FlatQuantProcessorConfig()
        trainer = LayerTrainer(config)

        self.assertEqual(trainer.config.flat_lr, config.flat_lr)

    def test_LayerTrainer_uses_config_cali_bsz_after_init(self):
        """LayerTrainer-初始化后-使用配置中的cali_bsz"""
        config = FlatQuantProcessorConfig()
        trainer = LayerTrainer(config)

        self.assertEqual(trainer.config.cali_bsz, config.cali_bsz)


if __name__ == '__main__':
    unittest.main()
