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
from unittest.mock import Mock, MagicMock

import torch
import torch.nn as nn

from msmodelslim.ir.quarot import (
    QuarotOnlineRotationInfo,
    QuarotOnlineHeadRotationWrapper,
    QuarotOnlineKroneckerRotationWrapper,
    QuarotHeadsRotationHookIR,
    QuarotKroneckerRotationHookIR,
    RotationType,
    OnlineRotationInfo,
    BaseOnlineRotation,
    OnlineRotationWrapper,
    OnlineRotationInputHookIR,
    OnlineRotationOutputHookIR,
)


class TestQuarotOnlineRotationInfo(unittest.TestCase):
    """测试 QuarotOnlineRotationInfo 类"""

    def setUp(self):
        """设置测试环境"""
        self.rotation_o_proj = torch.randn(4, 4)
        self.rotation_o_proj_eye = torch.randn(8, 8)
        self.rotation_down_proj_m = torch.randn(4, 4)
        self.rotation_down_proj_n = torch.randn(8, 8)
        self.max_tp_size = 8

    def test_init(self):
        """测试初始化"""
        info = QuarotOnlineRotationInfo(
            rotation_o_proj=self.rotation_o_proj,
            rotation_o_proj_eye=self.rotation_o_proj_eye,
            rotation_down_proj_m=self.rotation_down_proj_m,
            rotation_down_proj_n=self.rotation_down_proj_n,
            max_tp_size=self.max_tp_size
        )
        self.assertTrue(torch.equal(info.heads_rotation, self.rotation_o_proj))
        self.assertTrue(torch.equal(info.heads_rotation_eye, self.rotation_o_proj_eye))
        self.assertTrue(torch.equal(info.kronecker_rotation_m, self.rotation_down_proj_m))
        self.assertTrue(torch.equal(info.kronecker_rotation_n, self.rotation_down_proj_n))
        self.assertEqual(info.max_tp_size, self.max_tp_size)
        self.assertEqual(len(info.heads_rotation_layers), 0)
        self.assertEqual(len(info.kronecker_rotation_layers), 0)

    def test_add_rotation_layer(self):
        """测试添加旋转层"""
        info = QuarotOnlineRotationInfo(
            rotation_o_proj=self.rotation_o_proj,
            rotation_o_proj_eye=self.rotation_o_proj_eye,
            rotation_down_proj_m=self.rotation_down_proj_m,
            rotation_down_proj_n=self.rotation_down_proj_n,
            max_tp_size=self.max_tp_size
        )
        info.add_rotation_layer("layer1")
        info.add_rotation_layer("layer2")
        self.assertEqual(len(info.heads_rotation_layers), 2)
        self.assertIn("layer1", info.heads_rotation_layers)
        self.assertIn("layer2", info.heads_rotation_layers)

    def test_add_kronecker_rotation_layer(self):
        """测试添加Kronecker旋转层"""
        info = QuarotOnlineRotationInfo(
            rotation_o_proj=self.rotation_o_proj,
            rotation_o_proj_eye=self.rotation_o_proj_eye,
            rotation_down_proj_m=self.rotation_down_proj_m,
            rotation_down_proj_n=self.rotation_down_proj_n,
            max_tp_size=self.max_tp_size
        )
        info.add_kronecker_rotation_layer("layer1")
        info.add_kronecker_rotation_layer("layer2")
        self.assertEqual(len(info.kronecker_rotation_layers), 2)
        self.assertIn("layer1", info.kronecker_rotation_layers)
        self.assertIn("layer2", info.kronecker_rotation_layers)

    def test_get_quarot_save_info(self):
        """测试获取保存信息"""
        info = QuarotOnlineRotationInfo(
            rotation_o_proj=self.rotation_o_proj,
            rotation_o_proj_eye=self.rotation_o_proj_eye,
            rotation_down_proj_m=self.rotation_down_proj_m,
            rotation_down_proj_n=self.rotation_down_proj_n,
            max_tp_size=self.max_tp_size
        )
        info.add_rotation_layer("layer1")
        info.add_kronecker_rotation_layer("layer2")
        
        save_info = info.get_quarot_save_info()
        self.assertEqual(save_info["max_tp_size"], self.max_tp_size)
        self.assertEqual(save_info["heads_rotation"]["layers"], ["layer1"])
        self.assertEqual(save_info["kronecker_rotation"]["layers"], ["layer2"])
        
        # 验证返回的是副本
        info.add_rotation_layer("layer3")
        self.assertEqual(len(save_info["heads_rotation"]["layers"]), 1)


class TestQuarotOnlineHeadRotationWrapper(unittest.TestCase):
    """测试 QuarotOnlineHeadRotationWrapper 类"""

    def setUp(self):
        """设置测试环境"""
        self.rotation_o_proj = torch.eye(4)
        self.rotation_o_proj_eye = torch.eye(8)
        self.rotation_info = QuarotOnlineRotationInfo(
            rotation_o_proj=self.rotation_o_proj,
            rotation_o_proj_eye=self.rotation_o_proj_eye,
            rotation_down_proj_m=None,
            rotation_down_proj_n=None,
            max_tp_size=8
        )
        self.wrapped_module = nn.Linear(32, 16)
        self.layer_name = "test_layer"

    def test_init(self):
        """测试初始化"""
        wrapper = QuarotOnlineHeadRotationWrapper(
            self.wrapped_module,
            self.layer_name,
            self.rotation_info
        )
        self.assertEqual(wrapper.layer_name, self.layer_name)
        self.assertEqual(wrapper.rotation_info, self.rotation_info)
        self.assertEqual(wrapper.wrapped_module, self.wrapped_module)
        self.assertIn(self.layer_name, self.rotation_info.heads_rotation_layers)

    def test_forward(self):
        """测试前向传播"""
        wrapper = QuarotOnlineHeadRotationWrapper(
            self.wrapped_module,
            self.layer_name,
            self.rotation_info
        )
        x = torch.randn(2, 32)
        output = wrapper(x)
        self.assertEqual(output.shape, (2, 16))

    def test_extra_repr(self):
        """测试额外表示"""
        wrapper = QuarotOnlineHeadRotationWrapper(
            self.wrapped_module,
            self.layer_name,
            self.rotation_info
        )
        repr_str = wrapper.extra_repr()
        self.assertIn("heads_rotation", repr_str)
        self.assertIn("Q:4x4", repr_str)
        self.assertIn("I:8x8", repr_str)

    def test_apply_rotation(self):
        """测试旋转应用"""
        wrapper = QuarotOnlineHeadRotationWrapper(
            self.wrapped_module,
            self.layer_name,
            self.rotation_info
        )
        x = torch.randn(2, 32)
        rotated = wrapper._apply_rotation(x)
        self.assertEqual(rotated.shape, x.shape)


class TestQuarotOnlineKroneckerRotationWrapper(unittest.TestCase):
    """测试 QuarotOnlineKroneckerRotationWrapper 类"""

    def setUp(self):
        """设置测试环境"""
        self.rotation_m = torch.eye(4)
        self.rotation_n = torch.eye(8)
        self.rotation_info = QuarotOnlineRotationInfo(
            rotation_o_proj=None,
            rotation_o_proj_eye=None,
            rotation_down_proj_m=self.rotation_m,
            rotation_down_proj_n=self.rotation_n,
            max_tp_size=8
        )
        self.wrapped_module = nn.Linear(32, 16)
        self.layer_name = "test_layer"

    def test_init(self):
        """测试初始化"""
        wrapper = QuarotOnlineKroneckerRotationWrapper(
            self.wrapped_module,
            self.layer_name,
            self.rotation_info
        )
        self.assertEqual(wrapper.layer_name, self.layer_name)
        self.assertEqual(wrapper.rotation_info, self.rotation_info)
        self.assertEqual(wrapper.wrapped_module, self.wrapped_module)
        self.assertIn(self.layer_name, self.rotation_info.kronecker_rotation_layers)

    def test_forward(self):
        """测试前向传播"""
        wrapper = QuarotOnlineKroneckerRotationWrapper(
            self.wrapped_module,
            self.layer_name,
            self.rotation_info
        )
        x = torch.randn(2, 32)
        output = wrapper(x)
        self.assertEqual(output.shape, (2, 16))

    def test_extra_repr(self):
        """测试额外表示"""
        wrapper = QuarotOnlineKroneckerRotationWrapper(
            self.wrapped_module,
            self.layer_name,
            self.rotation_info
        )
        repr_str = wrapper.extra_repr()
        self.assertIn("kronecker_rotation", repr_str)
        self.assertIn("M:4x4", repr_str)
        self.assertIn("N:8x8", repr_str)

    def test_apply_kronecker_rotation(self):
        """测试Kronecker旋转应用"""
        wrapper = QuarotOnlineKroneckerRotationWrapper(
            self.wrapped_module,
            self.layer_name,
            self.rotation_info
        )
        x = torch.randn(2, 32)
        rotated = wrapper._apply_kronecker_rotation(x)
        self.assertEqual(rotated.shape, x.shape)


class TestQuarotHeadsRotationHookIR(unittest.TestCase):
    """测试 QuarotHeadsRotationHookIR 类"""

    def setUp(self):
        """设置测试环境"""
        self.rotation_o_proj = torch.eye(4)
        self.rotation_o_proj_eye = torch.eye(8)
        self.rotation_info = QuarotOnlineRotationInfo(
            rotation_o_proj=self.rotation_o_proj,
            rotation_o_proj_eye=self.rotation_o_proj_eye,
            rotation_down_proj_m=None,
            rotation_down_proj_n=None,
            max_tp_size=8
        )
        self.layer_name = "test_layer"

    def test_init(self):
        """测试初始化"""
        hook_ir = QuarotHeadsRotationHookIR(self.layer_name, self.rotation_info)
        self.assertEqual(hook_ir.layer_name, self.layer_name)
        self.assertEqual(hook_ir.rotation_info, self.rotation_info)

    def test_call(self):
        """测试__call__方法"""
        hook_ir = QuarotHeadsRotationHookIR(self.layer_name, self.rotation_info)
        module = nn.Linear(32, 16)
        x = torch.randn(2, 32)
        args = (x,)
        result = hook_ir(module, args)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].shape, x.shape)

    def test_wrapper_module(self):
        """测试wrapper_module方法"""
        hook_ir = QuarotHeadsRotationHookIR(self.layer_name, self.rotation_info)
        module = nn.Linear(32, 16)
        wrapper = hook_ir.wrapper_module(module)
        self.assertIsInstance(wrapper, QuarotOnlineHeadRotationWrapper)
        self.assertEqual(wrapper.wrapped_module, module)


class TestQuarotKroneckerRotationHookIR(unittest.TestCase):
    """测试 QuarotKroneckerRotationHookIR 类"""

    def setUp(self):
        """设置测试环境"""
        self.rotation_m = torch.eye(4)
        self.rotation_n = torch.eye(8)
        self.rotation_info = QuarotOnlineRotationInfo(
            rotation_o_proj=None,
            rotation_o_proj_eye=None,
            rotation_down_proj_m=self.rotation_m,
            rotation_down_proj_n=self.rotation_n,
            max_tp_size=8
        )
        self.layer_name = "test_layer"

    def test_init(self):
        """测试初始化"""
        hook_ir = QuarotKroneckerRotationHookIR(self.layer_name, self.rotation_info)
        self.assertEqual(hook_ir.layer_name, self.layer_name)
        self.assertEqual(hook_ir.rotation_info, self.rotation_info)

    def test_call(self):
        """测试__call__方法"""
        hook_ir = QuarotKroneckerRotationHookIR(self.layer_name, self.rotation_info)
        module = nn.Linear(32, 16)
        x = torch.randn(2, 32)
        args = (x,)
        result = hook_ir(module, args)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].shape, x.shape)


class TestRotationType(unittest.TestCase):
    """测试 RotationType 枚举"""

    def test_enum_values(self):
        """测试枚举值"""
        self.assertEqual(RotationType.INPUT, "input")
        self.assertEqual(RotationType.OUTPUT, "output")
        self.assertEqual(RotationType.REPLACE, "replace")
        self.assertEqual(RotationType.OFFLINE, "offline")


class TestOnlineRotationInfo(unittest.TestCase):
    """测试 OnlineRotationInfo 数据类"""

    def test_init(self):
        """测试初始化"""
        rotation_matrix = torch.randn(4, 4)
        rotation_type = RotationType.INPUT
        layer_name = "test_layer"
        
        info = OnlineRotationInfo(
            rotation_matrix=rotation_matrix,
            rotation_type=rotation_type,
            layer_name=layer_name
        )
        self.assertTrue(torch.equal(info.rotation_matrix, rotation_matrix))
        self.assertEqual(info.rotation_type, rotation_type)
        self.assertEqual(info.layer_name, layer_name)
        self.assertIsNone(info.rotation_side)

    def test_init_with_rotation_side(self):
        """测试带rotation_side的初始化"""
        rotation_matrix = torch.randn(4, 4)
        rotation_type = RotationType.OFFLINE
        layer_name = "test_layer"
        rotation_side = "right"
        
        info = OnlineRotationInfo(
            rotation_matrix=rotation_matrix,
            rotation_type=rotation_type,
            layer_name=layer_name,
            rotation_side=rotation_side
        )
        self.assertEqual(info.rotation_side, rotation_side)


class TestBaseOnlineRotation(unittest.TestCase):
    """测试 BaseOnlineRotation 类"""

    def setUp(self):
        """设置测试环境"""
        self.rotation_matrix = torch.eye(4)
        self.rotation_info = OnlineRotationInfo(
            rotation_matrix=self.rotation_matrix,
            rotation_type=RotationType.INPUT,
            layer_name="test_layer"
        )
        self.base_rotation = BaseOnlineRotation()
        self.base_rotation._init_rotation_common("test_layer", self.rotation_info)

    def test_init_rotation_common(self):
        """测试初始化公共方法"""
        self.assertEqual(self.base_rotation.layer_name, "test_layer")
        self.assertEqual(self.base_rotation.rotation_info, self.rotation_info)

    def test_apply_rotation_1d(self):
        """测试1D张量旋转"""
        x = torch.randn(4)
        rotated = self.base_rotation._apply_rotation(x)
        self.assertEqual(rotated.shape, x.shape)

    def test_apply_rotation_2d(self):
        """测试2D张量旋转"""
        x = torch.randn(2, 4)
        rotated = self.base_rotation._apply_rotation(x)
        self.assertEqual(rotated.shape, x.shape)

    def test_apply_rotation_3d(self):
        """测试3D张量旋转"""
        x = torch.randn(2, 3, 4)
        rotated = self.base_rotation._apply_rotation(x)
        self.assertEqual(rotated.shape, x.shape)

    def test_apply_rotation_4d(self):
        """测试4D张量旋转"""
        x = torch.randn(2, 3, 4, 4)
        rotated = self.base_rotation._apply_rotation(x)
        self.assertEqual(rotated.shape, x.shape)


class TestOnlineRotationWrapper(unittest.TestCase):
    """测试 OnlineRotationWrapper 类"""

    def setUp(self):
        """设置测试环境"""
        self.rotation_matrix = torch.eye(4)
        self.rotation_info = OnlineRotationInfo(
            rotation_matrix=self.rotation_matrix,
            rotation_type=RotationType.REPLACE,
            layer_name="test_layer"
        )
        self.wrapped_module = nn.Linear(4, 4)

    def test_init(self):
        """测试初始化"""
        wrapper = OnlineRotationWrapper(
            self.wrapped_module,
            "test_layer",
            self.rotation_info
        )
        self.assertEqual(wrapper.layer_name, "test_layer")
        self.assertEqual(wrapper.rotation_info, self.rotation_info)
        self.assertEqual(wrapper.wrapped_module, self.wrapped_module)

    def test_forward(self):
        """测试前向传播"""
        wrapper = OnlineRotationWrapper(
            self.wrapped_module,
            "test_layer",
            self.rotation_info
        )
        x = torch.randn(2, 4)
        output = wrapper(x)
        self.assertEqual(output.shape, x.shape)


class TestOnlineRotationInputHookIR(unittest.TestCase):
    """测试 OnlineRotationInputHookIR 类"""

    def setUp(self):
        """设置测试环境"""
        self.rotation_matrix = torch.eye(4)
        self.rotation_info = OnlineRotationInfo(
            rotation_matrix=self.rotation_matrix,
            rotation_type=RotationType.INPUT,
            layer_name="test_layer"
        )

    def test_init(self):
        """测试初始化"""
        hook_ir = OnlineRotationInputHookIR("test_layer", self.rotation_info)
        self.assertEqual(hook_ir.layer_name, "test_layer")
        self.assertEqual(hook_ir.rotation_info, self.rotation_info)

    def test_call(self):
        """测试__call__方法"""
        hook_ir = OnlineRotationInputHookIR("test_layer", self.rotation_info)
        module = nn.Linear(4, 4)
        x = torch.randn(2, 4)
        args = (x,)
        result = hook_ir(module, args)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].shape, x.shape)

    def test_call_no_args(self):
        """测试无参数时抛出异常"""
        hook_ir = OnlineRotationInputHookIR("test_layer", self.rotation_info)
        module = nn.Linear(4, 4)
        args = ()
        with self.assertRaises(ValueError):
            hook_ir(module, args)


class TestOnlineRotationOutputHookIR(unittest.TestCase):
    """测试 OnlineRotationOutputHookIR 类"""

    def setUp(self):
        """设置测试环境"""
        self.rotation_matrix = torch.eye(4)
        self.rotation_info = OnlineRotationInfo(
            rotation_matrix=self.rotation_matrix,
            rotation_type=RotationType.OUTPUT,
            layer_name="test_layer"
        )

    def test_init(self):
        """测试初始化"""
        hook_ir = OnlineRotationOutputHookIR("test_layer", self.rotation_info)
        self.assertEqual(hook_ir.layer_name, "test_layer")
        self.assertEqual(hook_ir.rotation_info, self.rotation_info)

    def test_call(self):
        """测试__call__方法"""
        hook_ir = OnlineRotationOutputHookIR("test_layer", self.rotation_info)
        module = nn.Linear(4, 4)
        x = torch.randn(2, 4)
        output = module(x)
        rotated_output = hook_ir(module, (x,), output)
        self.assertEqual(rotated_output.shape, output.shape)

    def test_wrapper_module_with_tuple_output(self):
        """测试wrapper_module处理元组输出"""
        hook_ir = OnlineRotationOutputHookIR("test_layer", self.rotation_info)
        
        class TupleOutputModule(nn.Module):
            def forward(self, x):
                return (x, x)
        
        module = TupleOutputModule()
        wrapper = hook_ir.wrapper_module(module)
        x = torch.randn(2, 4)
        output = wrapper(x)
        self.assertIsInstance(output, tuple)
        self.assertEqual(len(output), 2)
        self.assertEqual(output[0].shape, (2, 4))


if __name__ == '__main__':
    unittest.main()
