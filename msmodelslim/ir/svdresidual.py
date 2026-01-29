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


import torch
from torch import nn
from typing import Any, Dict, List, Optional, Tuple
from .wrapper import WrapperIR, HookIR


class SVDResidualWrapper(WrapperIR):
    """    
    该类继承自WrapperIR，包装AutoFakeQuantLinear实例
    """
    def __init__(
            self,
            module: nn.Module
    ):
        """
        初始化FlatQuantOnlineWrapper包装器。
        
        Args:
            module: 被包装的AutoFakeQuantLinear实例
            layer_name: 层名称，用于保存时标识
            rotation_info: 旋转矩阵信息
        """
        super().__init__(module)
        # TODO: 需确认，这个参数在description json中为大写，是否可行？
        self.L1 = None
        self.L2 = None
    
    @staticmethod
    def is_atomic() -> bool:
        """
        如果该伪量化IR是原子性的，则返回True，否则返回False。
        原子性伪量化IR是指该IR应当被视为一个整体，不能被拆分，哪怕其内部包含其他伪量化IR。
        此处需要为False，因为要处理内部的其他伪量化IR
        """
        return False

    def _add_L1(self, L1: torch.Tensor):
        self.L1 = nn.Parameter(L1, requires_grad=False)

    def _add_L2(self, L2: torch.Tensor):
        self.L2 = nn.Parameter(L2, requires_grad=False)

class SVDResidualHookIR(HookIR):
    """
    该类实现了HookIR抽象基类，将hook信息转换为SVDResidualWrapper。
    """

    def __init__(self, L1, L2):
        """
        初始化SVDResidualHookIR。
        
        Args:
            
        """
        super().__init__()
        self.L1 = L1
        self.L2 = L2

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
        svd_ir = SVDResidualWrapper(module)
        svd_ir._add_L1(self.L1)
        svd_ir._add_L2(self.L2)
        return svd_ir
