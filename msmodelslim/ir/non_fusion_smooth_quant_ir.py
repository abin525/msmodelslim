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
import copy

import torch
from torch import nn as nn

from .wrapper import WrapperIR, HookIR


class Multiplier(nn.Module):
    def __init__(self, scale: torch.Tensor):
        super().__init__()
        self.mul_scale = torch.nn.Parameter(1/scale, requires_grad=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, tuple):
            x = x[0]
        x = torch.mul(x, self.mul_scale).to(dtype=x.dtype)
        return x


class MultipleInputSequential(nn.Sequential):
    """
    支持多输入的 Sequential 类
    
    继承自 nn.Sequential，但支持多个输入参数（*args, **kwargs），
    用于包装 Multiplier 和 Linear 模块。
    """
    def forward(self, *args, **kwargs):
        x, *other_args = args
        for module in self:
            x = module(x, *other_args, **kwargs)
        return x


def create_non_fusion_smooth_sequential(
    multiplier_module: nn.Module,
    linear_module: nn.Module
) -> MultipleInputSequential:
    """
    创建用于非融合 SmoothQuant 的 MultipleInputSequential 模块（div + linear），
    不再使用 IR 包装，直接作为替换模块使用。

    Args:
        multiplier_module: Multiplier 模块实例（包含 mul_scale 参数）
        linear_module: Linear 模块实例（weight 已被修改）

    Returns:
        MultipleInputSequential: (div, linear) 顺序模块
    """
    sequential_replacement = MultipleInputSequential()
    sequential_replacement.add_module(name="div", module=copy.deepcopy(multiplier_module))
    sequential_replacement.add_module(name="linear", module=linear_module)
    return sequential_replacement


class NonFusionSmoothQuantHookIR(HookIR):
    """
    非融合 SmoothQuant 的 HookIR 实现。

    持有一个 Multiplier（div）模块，在 wrapper_module(linear_module) 被调用时，
    创建并返回 MultipleInputSequential(div, linear)，用于替换原 Linear。
    """

    def __init__(self, multiplier_module: nn.Module):
        """
        初始化 NonFusionSmoothQuantHookIR。

        Args:
            multiplier_module: Multiplier 模块实例（div，包含 mul_scale 参数）
        """
        super().__init__()
        self.multiplier_module = multiplier_module

    def __call__(self, module: nn.Module, args: tuple) -> tuple:
        """
        实现 Callable 接口。本 HookIR 仅用于通过 wrapper_module 构建替换模块，
        不作为 forward hook 使用，此处直接透传输入。
        """
        return args

    def wrapper_module(self, linear_module: nn.Module) -> nn.Module:
        """
        根据持有的 multiplier 与传入的 linear 构建替换模块。

        Args:
            linear_module: 要替换的 Linear 模块（weight 已被修改）

        Returns:
            MultipleInputSequential: (div, linear) 顺序模块，用于替换原 Linear
        """
        return create_non_fusion_smooth_sequential(self.multiplier_module, linear_module)
