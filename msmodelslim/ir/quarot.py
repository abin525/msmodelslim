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

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from msmodelslim.utils.logging import logger_setter
from .wrapper import WrapperIR, HookIR


class QuarotOnlineRotationInfo:
    """
    Quarot旋转矩阵信息。
    
    该类负责管理全局共享的旋转矩阵和层索引信息。
    """

    def __init__(
            self,
            rotation_o_proj: Optional[torch.Tensor],
            rotation_o_proj_eye: Optional[torch.Tensor],
            rotation_down_proj_m: Optional[torch.Tensor],
            rotation_down_proj_n: Optional[torch.Tensor],
            max_tp_size: int,
    ):
        """
        初始化QuarotRotationInfo。
        
        Args:
            rotation_o_proj: 普通旋转矩阵
            rotation_down_proj_m: Kronecker旋转矩阵M
            rotation_down_proj_n: Kronecker旋转矩阵N
        """
        self.heads_rotation = rotation_o_proj
        self.heads_rotation_eye = rotation_o_proj_eye
        self.kronecker_rotation_m = rotation_down_proj_m
        self.kronecker_rotation_n = rotation_down_proj_n
        self.max_tp_size = max_tp_size

        self.heads_rotation_layers: List[str] = []
        self.kronecker_rotation_layers: List[str] = []

    def add_rotation_layer(self, layer_name: str) -> None:
        """添加使用全局旋转矩阵的层名称。"""
        self.heads_rotation_layers.append(layer_name)

    def add_kronecker_rotation_layer(self, layer_name: str) -> None:
        """添加使用全局Kronecker旋转矩阵的层名称。"""
        self.kronecker_rotation_layers.append(layer_name)

    def get_quarot_save_info(self) -> Dict[str, Any]:
        """
        获取quarot相关的保存信息。
        
        Returns:
            包含旋转矩阵和层名称的字典
        """
        return {
            "max_tp_size": self.max_tp_size,
            "heads_rotation": {
                "layers": self.heads_rotation_layers.copy()
            },
            "kronecker_rotation": {
                "layers": self.kronecker_rotation_layers.copy()
            }
        }


@logger_setter()
class QuarotOnlineHeadRotationWrapper(WrapperIR):
    """
    直接进行旋转运算的包装器。
    
    该类继承自WrapperIR，包装AutoFakeQuantLinear实例，使用全局共享的旋转矩阵，
    在forward前添加旋转运算。
    """

    def __init__(
            self,
            module: nn.Module,
            layer_name: str,
            rotation_info: QuarotOnlineRotationInfo
    ):
        """
        初始化RotationWrapper包装器。
        
        Args:
            module: 被包装的AutoFakeQuantLinear实例
            layer_name: 层名称，用于保存时标识
            rotation_info: 旋转矩阵信息
        """
        super().__init__(module)
        self.layer_name = layer_name
        self.rotation_info = rotation_info
        self.rotation_info.add_rotation_layer(layer_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播，在AutoFakeQuantLinear前添加旋转运算。
        
        Args:
            x: 输入张量
            
        Returns:
            经过旋转运算和线性变换的输出张量
        """
        x_rotated = self._apply_rotation(x)
        return self.wrapped_module(x_rotated)

    def extra_repr(self) -> str:
        """
        返回额外的字符串表示，描述旋转矩阵信息。

        Returns:
            包含旋转矩阵信息的字符串
        """
        rot_1 = self.rotation_info.heads_rotation
        rot_2 = self.rotation_info.heads_rotation_eye

        return f"heads_rotation(Q:{rot_1.shape[0]}x{rot_1.shape[1]}, I:{rot_2.shape[0]}x{rot_2.shape[1]})"

    def _apply_rotation(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用旋转运算。
        
        Args:
            x: 输入张量
            
        Returns:
            旋转后的张量
        """
        rot_1 = self.rotation_info.heads_rotation
        rot_2 = self.rotation_info.heads_rotation_eye
        dtype = x.dtype
        device = x.device
        init_shape = x.shape
        scaled_x = x.reshape(-1, rot_1.shape[0], rot_2.shape[0])
        scaled_x = torch.matmul(rot_1.to(device, dtype).T, scaled_x).reshape(init_shape)
        return scaled_x.reshape(init_shape)


@logger_setter()
class QuarotOnlineKroneckerRotationWrapper(WrapperIR):
    """
    按Kronecker Product方式进行旋转的包装器。
    
    该类继承自WrapperIR，包装AutoFakeQuantLinear实例，使用全局共享的旋转矩阵，
    通过Kronecker Product组合后进行旋转运算。
    """

    def __init__(
            self,
            module: nn.Module,
            layer_name: str,
            rotation_info: QuarotOnlineRotationInfo
    ):
        """
        初始化KroneckerRotationWrapper包装器。
        
        Args:
            module: 被包装的AutoFakeQuantLinear实例
            layer_name: 层名称，用于保存时标识
            rotation_info: 旋转矩阵信息
        """
        super().__init__(module)
        self.layer_name = layer_name
        self.rotation_info = rotation_info
        self.rotation_info.add_kronecker_rotation_layer(layer_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播，在AutoFakeQuantLinear前添加Kronecker旋转运算。
        
        Args:
            x: 输入张量
            
        Returns:
            经过Kronecker旋转运算和线性变换的输出张量
        """
        x_rotated = self._apply_kronecker_rotation(x)
        return self.wrapped_module(x_rotated)

    def extra_repr(self) -> str:
        """
        返回额外的字符串表示，描述Kronecker旋转矩阵信息。

        Returns:
            包含Kronecker旋转矩阵信息的字符串
        """
        rot_1 = self.rotation_info.kronecker_rotation_m
        rot_2 = self.rotation_info.kronecker_rotation_n

        return f"kronecker_rotation(M:{rot_1.shape[0]}x{rot_1.shape[1]}, N:{rot_2.shape[0]}x{rot_2.shape[1]})"

    def _apply_kronecker_rotation(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用Kronecker Product旋转运算。
        
        Args:
            x: 输入张量
            
        Returns:
            Kronecker旋转后的张量
        """
        rot_1 = self.rotation_info.kronecker_rotation_m
        rot_2 = self.rotation_info.kronecker_rotation_n
        dtype = x.dtype
        device = x.device
        init_shape = x.shape
        scaled_x = x.reshape(-1, rot_1.shape[0], rot_2.shape[0])
        scaled_x = torch.matmul(scaled_x, rot_2.to(device, dtype))
        scaled_x = torch.matmul(rot_1.to(device, dtype).T, scaled_x).reshape(init_shape)
        return scaled_x.reshape(init_shape)


@logger_setter()
class QuarotHeadsRotationHookIR(HookIR):
    """
    Quarot专用的HookIR实现，用于替代直接使用register_forward_pre_hook。
    
    该类实现了HookIR抽象基类，将hook信息转换为QuarotOnlineRotationWrapper。
    """

    def __init__(self, layer_name: str, rotation_info: QuarotOnlineRotationInfo):
        """
        初始化QuarotHookIR。
        
        Args:
            layer_name: 层名称
            rotation_info: 旋转矩阵信息
        """
        super().__init__()
        self.layer_name = layer_name
        self.rotation_info = rotation_info

    def __call__(
            self,
            module: nn.Module,
            args: Tuple[Any, ...],
    ) -> Tuple[Any, ...]:
        """
        实现Callable接口，作为hook函数被调用。
        
        Args:
            module: 被hook的模块
            args: 模块的输入参数

        Returns:
            处理后的输入参数和关键字参数
        """
        # 执行普通旋转运算
        dtype = args[0].dtype
        device = args[0].device
        x = args[0]
        init_shape = x.shape

        # 应用旋转运算
        rot_1 = self.rotation_info.heads_rotation
        rot_2 = self.rotation_info.heads_rotation_eye

        scaled_x = x.reshape(-1, rot_1.shape[0], rot_2.shape[0])
        scaled_x = torch.matmul(rot_1.to(device, dtype).T, scaled_x).reshape(init_shape)

        return (scaled_x,) + args[1:]

    def wrapper_module(self, module: nn.Module) -> WrapperIR:
        """
        实现HookIR抽象方法，返回QuarotOnlineRotationWrapper。
        
        Args:
            module: 要包装的模块
            
        Returns:
            QuarotOnlineRotationWrapper实例
        """
        # 将hook信息转换为WrapperIR
        self.remove_hook()
        return QuarotOnlineHeadRotationWrapper(module, self.layer_name, self.rotation_info)


@logger_setter()
class QuarotKroneckerRotationHookIR(HookIR):
    """
    Quarot专用的Kronecker HookIR实现，用于down_proj的Kronecker旋转。
    
    该类实现了HookIR抽象基类，将hook信息转换为QuarotOnlineKroneckerRotationWrapper。
    """

    def __init__(self, layer_name: str, rotation_info: QuarotOnlineRotationInfo):
        """
        初始化QuarotKroneckerHookIR。
        
        Args:
            layer_name: 层名称
            rotation_info: 旋转矩阵信息
        """
        super().__init__()
        self.layer_name = layer_name
        self.rotation_info = rotation_info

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
        # 执行Kronecker旋转运算
        dtype = args[0].dtype
        device = args[0].device
        x = args[0]
        init_shape = x.shape

        # 使用rotation_info中的Kronecker旋转矩阵进行运算
        rot_1 = self.rotation_info.kronecker_rotation_m
        rot_2 = self.rotation_info.kronecker_rotation_n

        scaled_x = x.reshape(-1, rot_1.shape[0], rot_2.shape[0])
        scaled_x = torch.matmul(scaled_x, rot_2.to(device, dtype))
        scaled_x = torch.matmul(rot_1.to(device, dtype).T, scaled_x).reshape(init_shape)

        return (scaled_x,) + args[1:]

    def wrapper_module(self, module: nn.Module) -> WrapperIR:
        """
        实现HookIR抽象方法，返回QuarotOnlineKroneckerRotationWrapper。
        
        Args:
            module: 要包装的模块
            
        Returns:
            QuarotOnlineKroneckerRotationWrapper实例
        """
        # 将hook信息转换为WrapperIR
        self.remove_hook()
        return QuarotOnlineKroneckerRotationWrapper(module, self.layer_name, self.rotation_info)


class OnlineRotationInfo:
    """
    简化的在线旋转矩阵信息类。
    
    该类负责管理旋转矩阵和配置信息，支持三种旋转模式：
    - input: 在模块输入处旋转
    - output: 在模块输出处旋转
    - replace: 替换模块，只执行旋转
    """

    def __init__(
            self,
            rotation_matrix: torch.Tensor,
            rotation_type: str,  # "input", "output", "replace"
            layer_name: str,
    ):
        """
        初始化OnlineRotationInfo。
        
        Args:
            rotation_matrix: 旋转矩阵 R
            rotation_type: 旋转类型 ("input", "output", "replace")
            layer_name: 层名称
        """
        self.rotation_matrix = rotation_matrix
        self.rotation_type = rotation_type
        self.layer_name = layer_name
        self.rotation_layers: List[str] = []

    def add_rotation_layer(self, layer_name: str) -> None:
        """添加使用旋转矩阵的层名称。"""
        if layer_name not in self.rotation_layers:
            self.rotation_layers.append(layer_name)

    def get_rotation_save_info(self) -> Dict[str, Any]:
        """
        获取旋转相关的保存信息。
        
        Returns:
            包含旋转矩阵和层名称的字典
        """
        return {
            "rotation_type": self.rotation_type,
            "rotation_matrix_shape": list(self.rotation_matrix.shape),
            "layers": self.rotation_layers.copy()
        }


@logger_setter()
class OnlineRotationWrapper(WrapperIR):
    """
    通用的在线旋转包装器，用于替换模块。
    
    该类继承自WrapperIR，用于替换模块，只执行旋转运算而不调用原模块。
    """

    def __init__(
            self,
            module: nn.Module,
            layer_name: str,
            rotation_info: OnlineRotationInfo
    ):
        """
        初始化OnlineRotationWrapper。
        
        Args:
            module: 被包装的模块（用于保存时保留原模块信息）
            layer_name: 层名称，用于保存时标识
            rotation_info: 旋转矩阵信息
        """
        super().__init__(module)
        self.layer_name = layer_name
        self.rotation_info = rotation_info
        self.rotation_info.add_rotation_layer(layer_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播，只执行旋转运算，不调用原模块。
        
        Args:
            x: 输入张量
            
        Returns:
            旋转后的张量
        """
        return self._apply_rotation(x)

    def extra_repr(self) -> str:
        """
        返回额外的字符串表示，描述旋转矩阵信息。

        Returns:
            包含旋转矩阵信息的字符串
        """
        rot = self.rotation_info.rotation_matrix
        return f"online_rotation(type:{self.rotation_info.rotation_type}, R:{rot.shape[0]}x{rot.shape[1]})"

    def _apply_rotation(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用旋转运算 x @ R.T。
        
        Args:
            x: 输入张量
            
        Returns:
            旋转后的张量
        """
        rot = self.rotation_info.rotation_matrix
        dtype = x.dtype
        device = x.device
        init_shape = x.shape
        
        # 确保 x 的最后一个维度与旋转矩阵匹配
        # x: [..., dim] -> [..., dim] @ R.T
        if len(init_shape) == 1:
            # 1D tensor: [dim]
            x_reshaped = x.unsqueeze(0)  # [1, dim]
            rotated = torch.matmul(x_reshaped, rot.T.to(device, dtype))
            return rotated.squeeze(0)
        elif len(init_shape) == 2:
            # 2D tensor: [batch, dim]
            rotated = torch.matmul(x, rot.T.to(device, dtype))
            return rotated
        else:
            # 3D+ tensor: [..., batch, dim] -> flatten last two dims
            x_flat = x.reshape(-1, init_shape[-1])
            rotated_flat = torch.matmul(x_flat, rot.T.to(device, dtype))
            return rotated_flat.reshape(*init_shape[:-1], rotated_flat.shape[-1])


@logger_setter()
class OnlineRotationInputHookIR(HookIR):
    """
    通用的在线旋转输入HookIR实现，用于输入旋转。
    
    该类实现了HookIR抽象基类，支持在模块输入处应用旋转（forward_pre_hook）。
    """

    def __init__(self, layer_name: str, rotation_info: OnlineRotationInfo):
        """
        初始化OnlineRotationInputHookIR。
        
        Args:
            layer_name: 层名称
            rotation_info: 旋转矩阵信息
        """
        super().__init__()
        self.layer_name = layer_name
        self.rotation_info = rotation_info
        self.rotation_info.add_rotation_layer(layer_name)

    def __call__(
            self,
            module: nn.Module,
            args: Tuple[Any, ...],
    ) -> Tuple[Any, ...]:
        """
        实现Callable接口，作为forward_pre_hook被调用。
        
        Args:
            module: 被hook的模块
            args: 模块的输入参数
            
        Returns:
            处理后的输入参数
        """
        # 输入旋转：x @ R.T
        if len(args) == 0:
            raise ValueError("Input rotation hook requires input arguments")
        x = args[0]
        rotated_x = self._apply_rotation(x)
        return (rotated_x,) + args[1:]

    def _apply_rotation(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用旋转运算 x @ R.T。
        
        Args:
            x: 输入张量
            
        Returns:
            旋转后的张量
        """
        rot = self.rotation_info.rotation_matrix
        dtype = x.dtype
        device = x.device
        init_shape = x.shape
        
        # 确保 x 的最后一个维度与旋转矩阵匹配
        if len(init_shape) == 1:
            # 1D tensor: [dim]
            x_reshaped = x.unsqueeze(0)  # [1, dim]
            rotated = torch.matmul(x_reshaped, rot.T.to(device, dtype))
            return rotated.squeeze(0)
        elif len(init_shape) == 2:
            # 2D tensor: [batch, dim]
            rotated = torch.matmul(x, rot.T.to(device, dtype))
            return rotated
        else:
            # 3D+ tensor: [..., batch, dim] -> flatten last two dims
            x_flat = x.reshape(-1, init_shape[-1])
            rotated_flat = torch.matmul(x_flat, rot.T.to(device, dtype))
            return rotated_flat.reshape(*init_shape[:-1], rotated_flat.shape[-1])

    def wrapper_module(self, module: nn.Module) -> WrapperIR:
        """
        实现HookIR抽象方法，返回包装了旋转的模块。
        
        Args:
            module: 要包装的模块
            
        Returns:
            包装了输入旋转的模块
        """
        self.remove_hook()
        # 对于input类型，创建一个包装器，在forward中应用旋转但保留原模块功能
        class RotationInputModuleWrapper(WrapperIR):
            def __init__(self, wrapped_module, layer_name, rotation_info):
                super().__init__(wrapped_module)
                self.layer_name = layer_name
                self.rotation_info = rotation_info
            
            def forward(self, *args, **kwargs):
                # 输入旋转：先旋转输入，再执行原模块
                if len(args) > 0:
                    rotated_input = self._apply_rotation(args[0])
                    new_args = (rotated_input,) + args[1:]
                    return self.wrapped_module(*new_args, **kwargs)
                return self.wrapped_module(*args, **kwargs)
            
            def _apply_rotation(self, x: torch.Tensor) -> torch.Tensor:
                rot = self.rotation_info.rotation_matrix
                dtype = x.dtype
                device = x.device
                init_shape = x.shape
                
                if len(init_shape) == 1:
                    x_reshaped = x.unsqueeze(0)
                    rotated = torch.matmul(x_reshaped, rot.T.to(device, dtype))
                    return rotated.squeeze(0)
                elif len(init_shape) == 2:
                    rotated = torch.matmul(x, rot.T.to(device, dtype))
                    return rotated
                else:
                    x_flat = x.reshape(-1, init_shape[-1])
                    rotated_flat = torch.matmul(x_flat, rot.T.to(device, dtype))
                    return rotated_flat.reshape(*init_shape[:-1], rotated_flat.shape[-1])
        
        return RotationInputModuleWrapper(module, self.layer_name, self.rotation_info)


@logger_setter()
class OnlineRotationOutputHookIR(HookIR):
    """
    通用的在线旋转输出HookIR实现，用于输出旋转。
    
    该类实现了HookIR抽象基类，支持在模块输出处应用旋转（forward_hook）。
    """

    def __init__(self, layer_name: str, rotation_info: OnlineRotationInfo):
        """
        初始化OnlineRotationOutputHookIR。
        
        Args:
            layer_name: 层名称
            rotation_info: 旋转矩阵信息
        """
        super().__init__()
        self.layer_name = layer_name
        self.rotation_info = rotation_info
        self.rotation_info.add_rotation_layer(layer_name)

    def __call__(
            self,
            module: nn.Module,
            args: Tuple[Any, ...],
            output: torch.Tensor,
    ) -> torch.Tensor:
        """
        实现Callable接口，作为forward_hook被调用。
        
        Args:
            module: 被hook的模块
            args: 模块的输入参数
            output: 模块的输出
            
        Returns:
            处理后的输出
        """
        # 输出旋转：output @ R.T
        rotated_output = self._apply_rotation(output)
        return rotated_output

    def _apply_rotation(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用旋转运算 x @ R.T。
        
        Args:
            x: 输入张量
            
        Returns:
            旋转后的张量
        """
        rot = self.rotation_info.rotation_matrix
        dtype = x.dtype
        device = x.device
        init_shape = x.shape
        
        # 确保 x 的最后一个维度与旋转矩阵匹配
        if len(init_shape) == 1:
            # 1D tensor: [dim]
            x_reshaped = x.unsqueeze(0)  # [1, dim]
            rotated = torch.matmul(x_reshaped, rot.T.to(device, dtype))
            return rotated.squeeze(0)
        elif len(init_shape) == 2:
            # 2D tensor: [batch, dim]
            rotated = torch.matmul(x, rot.T.to(device, dtype))
            return rotated
        else:
            # 3D+ tensor: [..., batch, dim] -> flatten last two dims
            x_flat = x.reshape(-1, init_shape[-1])
            rotated_flat = torch.matmul(x_flat, rot.T.to(device, dtype))
            return rotated_flat.reshape(*init_shape[:-1], rotated_flat.shape[-1])

    def wrapper_module(self, module: nn.Module) -> WrapperIR:
        """
        实现HookIR抽象方法，返回包装了旋转的模块。
        
        Args:
            module: 要包装的模块
            
        Returns:
            包装了输出旋转的模块
        """
        self.remove_hook()
        # 对于output类型，创建一个包装器，在forward中应用旋转但保留原模块功能
        class RotationOutputModuleWrapper(WrapperIR):
            def __init__(self, wrapped_module, layer_name, rotation_info):
                super().__init__(wrapped_module)
                self.layer_name = layer_name
                self.rotation_info = rotation_info
            
            def forward(self, *args, **kwargs):
                # 输出旋转：先执行原模块，再旋转输出
                output = self.wrapped_module(*args, **kwargs)
                return self._apply_rotation(output)
            
            def _apply_rotation(self, x: torch.Tensor) -> torch.Tensor:
                rot = self.rotation_info.rotation_matrix
                dtype = x.dtype
                device = x.device
                init_shape = x.shape
                
                if len(init_shape) == 1:
                    x_reshaped = x.unsqueeze(0)
                    rotated = torch.matmul(x_reshaped, rot.T.to(device, dtype))
                    return rotated.squeeze(0)
                elif len(init_shape) == 2:
                    rotated = torch.matmul(x, rot.T.to(device, dtype))
                    return rotated
                else:
                    x_flat = x.reshape(-1, init_shape[-1])
                    rotated_flat = torch.matmul(x_flat, rot.T.to(device, dtype))
                    return rotated_flat.reshape(*init_shape[:-1], rotated_flat.shape[-1])
        
        return RotationOutputModuleWrapper(module, self.layer_name, self.rotation_info)
