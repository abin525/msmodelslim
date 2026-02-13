# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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


from typing import Any, Tuple

import torch
from torch import nn

from .wrapper import WrapperIR, HookIR


class SVDResidualWrapper(WrapperIR):
    """    
    该类继承自WrapperIR，包装AutoFakeQuantLinear实例
    """
    def __init__(
            self,
            module: nn.Module,
            svd_lowrank_left: torch.Tensor,
            svd_lowrank_right: torch.Tensor
    ):
        """
        初始化FlatQuantOnlineWrapper包装器。
        
        Args:
            module: 被包装的AutoFakeQuantLinear实例
            layer_name: 层名称，用于保存时标识
            rotation_info: 旋转矩阵信息
        """
        super().__init__(module)
        self.svd_lowrank_left = nn.Parameter(svd_lowrank_left, requires_grad=False)
        self.svd_lowrank_right = nn.Parameter(svd_lowrank_right, requires_grad=False)
    
    @staticmethod
    def is_atomic() -> bool:
        """该 IR 需要递归处理内部模块，因此返回 ``False``。"""
        return True
        # return False


class SVDResidualHookIR(HookIR):
    """
    该类实现了HookIR抽象基类，将hook信息转换为SVDResidualWrapper。
    """

    def __init__(self, svd_lowrank_left: torch.Tensor, svd_lowrank_right: torch.Tensor):
        """
        初始化SVDResidualHookIR。
        
        Args:
            
        """
        super().__init__()
        self.svd_lowrank_left = svd_lowrank_left
        self.svd_lowrank_right = svd_lowrank_right

    def __call__(
            self,
            module: nn.Module,
            args: Tuple[Any, ...],
    ) -> Tuple[Any, ...]:
        """
        实现Callable接口，作为hook函数被调用。
        
        Args:
            module: 被hook的模块
            args: 模块的输入
            
        Returns:
            处理后的输入
        """
        x = args[0]
        return x

    def wrapper_module(self, module: nn.Module) -> WrapperIR:
        """
        实现HookIR抽象方法，返回SVDResidualWrapper。
        
        Args:
            module: 要包装的模块
            
        Returns:
            SVDResidualWrapper实例
        """
        self.remove_hook()
        return SVDResidualWrapper(module, self.svd_lowrank_left, self.svd_lowrank_right)
