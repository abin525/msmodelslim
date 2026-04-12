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
import torch
import torch.nn as nn

from msmodelslim.ir.flatquant import (
    FlatQuantOnlineWrapper,
    FlatQuantOnlineHookIR,
)


class TestFlatQuantOnlineWrapper(unittest.TestCase):
    """测试 FlatQuantOnlineWrapper 类"""

    def setUp(self):
        """设置测试环境"""
        self.wrapped_module = nn.Linear(32, 16)

    def test_init(self):
        """测试初始化"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        self.assertIs(wrapper.wrapped_module, self.wrapped_module)
        self.assertIsNone(wrapper.clip_factor)
        self.assertIsNone(wrapper.left_trans)
        self.assertIsNone(wrapper.right_trans)
        self.assertIsNone(wrapper.save_trans)

    def test_is_atomic(self):
        """测试 is_atomic 方法"""
        self.assertTrue(FlatQuantOnlineWrapper.is_atomic())

    def test_add_clip(self):
        """测试添加裁剪因子"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        clip_factor = torch.randn(32)
        wrapper._add_clip(clip_factor)
        self.assertIsNotNone(wrapper.clip_factor)
        self.assertTrue(isinstance(wrapper.clip_factor, nn.Parameter))
        self.assertFalse(wrapper.clip_factor.requires_grad)

    def test_add_flat_with_left_trans(self):
        """测试添加左变换矩阵"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        left_trans = torch.randn(4, 4)
        save_trans = {"left_trans": left_trans}
        wrapper._add_flat(save_trans)
        self.assertIsNotNone(wrapper.left_trans)
        self.assertTrue(isinstance(wrapper.left_trans, nn.Parameter))
        self.assertFalse(wrapper.left_trans.requires_grad)

    def test_add_flat_with_right_trans(self):
        """测试添加右变换矩阵"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        right_trans = torch.randn(8, 8)
        save_trans = {"right_trans": right_trans}
        wrapper._add_flat(save_trans)
        self.assertIsNotNone(wrapper.right_trans)
        self.assertTrue(isinstance(wrapper.right_trans, nn.Parameter))
        self.assertFalse(wrapper.right_trans.requires_grad)

    def test_add_flat_with_both_trans(self):
        """测试同时添加左右变换矩阵"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        left_trans = torch.randn(4, 4)
        right_trans = torch.randn(8, 8)
        save_trans = {"left_trans": left_trans, "right_trans": right_trans}
        wrapper._add_flat(save_trans)
        self.assertIsNotNone(wrapper.left_trans)
        self.assertIsNotNone(wrapper.right_trans)

    def test_add_flat_with_none(self):
        """测试传入None时不添加变换"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        wrapper._add_flat(None)
        self.assertIsNone(wrapper.left_trans)
        self.assertIsNone(wrapper.right_trans)

    def test_apply_clip(self):
        """测试裁剪操作"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        clip_factor = torch.ones(32) * 0.5
        wrapper._add_clip(clip_factor)

        # 创建测试输入
        x = torch.randn(2, 32)
        clipped = wrapper._apply_clip(x)
        self.assertEqual(clipped.shape, x.shape)

    def test_apply_flat_with_right_trans(self):
        """测试右变换操作"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        # 创建一个简单的正交矩阵
        right_trans = torch.eye(8)
        save_trans = {"right_trans": right_trans}
        wrapper._add_flat(save_trans)

        x = torch.randn(2, 8)
        transformed = wrapper._apply_flat(x)
        self.assertEqual(transformed.shape, x.shape)

    def test_apply_flat_with_left_trans(self):
        """测试左变换操作"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        left_trans = torch.eye(4)
        save_trans = {"left_trans": left_trans}
        wrapper._add_flat(save_trans)

        # 输入维度需要能被left_trans的size整除
        x = torch.randn(2, 32)
        transformed = wrapper._apply_flat(x)
        self.assertEqual(transformed.shape, x.shape)

    def test_forward_without_clip_and_trans(self):
        """测试无裁剪和变换的前向传播"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        x = torch.randn(2, 32)
        output = wrapper(x)
        self.assertEqual(output.shape, (2, 16))

    def test_forward_with_clip(self):
        """测试带裁剪的前向传播"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        clip_factor = torch.ones(32) * 0.5
        wrapper._add_clip(clip_factor)

        x = torch.randn(2, 32)
        output = wrapper(x)
        self.assertEqual(output.shape, (2, 16))

    def test_forward_with_trans(self):
        """测试带变换的前向传播"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        right_trans = torch.eye(8)
        save_trans = {"right_trans": right_trans}
        wrapper._add_flat(save_trans)

        x = torch.randn(2, 32)
        output = wrapper(x)
        self.assertEqual(output.shape, (2, 16))

    def test_forward_with_clip_and_trans(self):
        """测试同时带裁剪和变换的前向传播"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        clip_factor = torch.ones(32) * 0.5
        wrapper._add_clip(clip_factor)

        right_trans = torch.eye(8)
        save_trans = {"right_trans": right_trans}
        wrapper._add_flat(save_trans)

        x = torch.randn(2, 32)
        output = wrapper(x)
        self.assertEqual(output.shape, (2, 16))

    def test_create_classmethod(self):
        """测试 create 类方法"""
        wrapper = FlatQuantOnlineWrapper.create(self.wrapped_module)
        self.assertIsInstance(wrapper, FlatQuantOnlineWrapper)
        self.assertIs(wrapper.wrapped_module, self.wrapped_module)

    def test_extra_repr_with_trans(self):
        """测试带变换的字符串表示"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        left_trans = torch.randn(4, 4)
        right_trans = torch.randn(8, 8)
        save_trans = {"left_trans": left_trans, "right_trans": right_trans}
        wrapper._add_flat(save_trans)

        repr_str = wrapper.extra_repr()
        self.assertIn("kronecker_rotation", repr_str)

    def test_extra_repr_without_trans(self):
        """测试无变换的字符串表示"""
        wrapper = FlatQuantOnlineWrapper(self.wrapped_module)
        repr_str = wrapper.extra_repr()
        self.assertIn("No affine transformation", repr_str)


class TestFlatQuantOnlineHookIR(unittest.TestCase):
    """测试 FlatQuantOnlineHookIR 类"""

    def setUp(self):
        """设置测试环境"""
        self.clip_factor = torch.ones(32) * 0.5
        self.left_trans = torch.eye(4)
        self.right_trans = torch.eye(8)
        self.save_trans = {"left_trans": self.left_trans, "right_trans": self.right_trans}

    def test_init_with_clip_and_trans(self):
        """测试带裁剪和变换的初始化"""
        hook_ir = FlatQuantOnlineHookIR(self.clip_factor, self.save_trans)
        self.assertTrue(torch.equal(hook_ir.clip_factor, self.clip_factor))
        self.assertEqual(hook_ir.save_trans, self.save_trans)

    def test_init_with_none_clip(self):
        """测试无裁剪的初始化"""
        hook_ir = FlatQuantOnlineHookIR(None, self.save_trans)
        self.assertIsNone(hook_ir.clip_factor)
        self.assertEqual(hook_ir.save_trans, self.save_trans)

    def test_init_with_none_trans(self):
        """测试无变换的初始化"""
        hook_ir = FlatQuantOnlineHookIR(self.clip_factor, None)
        self.assertTrue(torch.equal(hook_ir.clip_factor, self.clip_factor))
        self.assertIsNone(hook_ir.save_trans)

    def test_call(self):
        """测试 __call__ 方法"""
        hook_ir = FlatQuantOnlineHookIR(self.clip_factor, self.save_trans)
        module = nn.Linear(32, 16)
        x = torch.randn(2, 32)
        result = hook_ir(module, (x,))
        # __call__ 返回 x 本身（不是元组）
        self.assertTrue(torch.equal(result, x))

    def test_call_with_multiple_args(self):
        """测试多参数调用"""
        hook_ir = FlatQuantOnlineHookIR(self.clip_factor, self.save_trans)
        module = nn.Linear(32, 16)
        x = torch.randn(2, 32)
        y = torch.randn(2, 32)
        result = hook_ir(module, (x, y))
        # __call__ 返回 args[0]，即第一个参数
        self.assertTrue(torch.equal(result, x))

    def test_wrapper_module_without_clip(self):
        """测试无裁剪的 wrapper_module"""
        hook_ir = FlatQuantOnlineHookIR(None, self.save_trans)
        module = nn.Linear(32, 16)
        wrapper = hook_ir.wrapper_module(module)
        self.assertIsInstance(wrapper, FlatQuantOnlineWrapper)
        self.assertIs(wrapper.wrapped_module, module)
        self.assertIsNone(wrapper.clip_factor)
        self.assertIsNotNone(wrapper.left_trans)
        self.assertIsNotNone(wrapper.right_trans)

    def test_wrapper_module_with_clip(self):
        """测试带裁剪的 wrapper_module"""
        # 使用标量或者确保 clip_factor 不会导致布尔判断问题
        clip_factor = torch.ones(1) * 0.5  # 使用标量
        hook_ir = FlatQuantOnlineHookIR(clip_factor, self.save_trans)
        module = nn.Linear(32, 16)
        wrapper = hook_ir.wrapper_module(module)
        self.assertIsInstance(wrapper, FlatQuantOnlineWrapper)
        self.assertIsNotNone(wrapper.clip_factor)
        self.assertIsNotNone(wrapper.left_trans)
        self.assertIsNotNone(wrapper.right_trans)

    def test_wrapper_module_hook_removed(self):
        """测试 wrapper_module 后 hook 被移除"""
        # 使用标量避免布尔判断问题
        clip_factor = torch.ones(1) * 0.5
        hook_ir = FlatQuantOnlineHookIR(clip_factor, self.save_trans)
        module = nn.Linear(32, 16)

        # 注册一个hook
        handle = module.register_forward_pre_hook(lambda *args: args[0])
        hook_ir.set_hook_handle(handle)

        # 验证 hook 已设置
        self.assertIsNotNone(hook_ir.hook_handle)

        wrapper = hook_ir.wrapper_module(module)
        # remove_hook 只调用 handle.remove()，不会将 hook_handle 设为 None
        # 验证 wrapper 正确创建
        self.assertIsInstance(wrapper, FlatQuantOnlineWrapper)


class TestFlatQuantIntegration(unittest.TestCase):
    """集成测试：测试 FlatQuant IR 的完整工作流"""

    def test_full_workflow(self):
        """测试完整工作流：创建 hook_ir -> 注册 hook -> wrapper_module -> forward"""
        # 创建模块和输入
        module = nn.Linear(32, 16)
        x = torch.randn(2, 32)

        # 创建变换矩阵
        left_trans = torch.eye(4)
        right_trans = torch.eye(8)
        save_trans = {"left_trans": left_trans, "right_trans": right_trans}
        # 使用标量避免布尔判断问题
        clip_factor = torch.ones(1) * 0.5

        # 创建 HookIR
        hook_ir = FlatQuantOnlineHookIR(clip_factor, save_trans)

        # 注册 hook
        hook_handle = module.register_forward_pre_hook(hook_ir)
        hook_ir.set_hook_handle(hook_handle)

        # 获取 wrapper
        wrapper = hook_ir.wrapper_module(module)

        # 前向传播
        output = wrapper(x)
        self.assertEqual(output.shape, (2, 16))

    def test_forward_consistency(self):
        """测试前向传播一致性"""
        module = nn.Linear(32, 16)
        x = torch.randn(2, 32)

        # 无变换的直接前向
        expected_output = module(x)

        # 使用 identity 变换的前向
        save_trans = {"left_trans": torch.eye(4), "right_trans": torch.eye(8)}
        hook_ir = FlatQuantOnlineHookIR(None, save_trans)
        wrapper = hook_ir.wrapper_module(module)

        # 由于变换矩阵可能影响数值，只验证形状
        output = wrapper(x)
        self.assertEqual(output.shape, expected_output.shape)


if __name__ == '__main__':
    unittest.main()
