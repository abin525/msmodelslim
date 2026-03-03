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
import functools
from typing import Dict, List, Any, Callable, Optional
import fnmatch

import torch
import torch.nn as nn
from tqdm import tqdm

from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.exception import UnexpectedError, UnsupportedError
from .interface import AttentionMSEAnalysisInterface
from .methods_base import AnalysisTargetMatcher, LayerAnalysisMethod, UnaryAnalysisMethod, BinaryAnalysisMethod

logger = get_logger()


class QuantileAnalysisMethod(UnaryAnalysisMethod, AnalysisTargetMatcher):
    """Quantile 分析方法。"""

    def __init__(self, sample_step: int = 100):
        self.sample_step = sample_step

    @property
    def name(self) -> str:
        return "quantile"

    @staticmethod
    def get_quantile_score(act: torch.Tensor, device: torch.device):
        """Helper method to compute quantile score from activation tensor"""
        act_max = torch.max(torch.abs(act))
        act = act.to(device)
        sorted_act = torch.sort(act)[0]
        sorted_act = sorted_act.to("cpu")
        number = len(sorted_act)
        number_1_4 = number // 4
        number_3_4 = number_1_4 * 3
        range_param = 2 * act_max / 254 / (sorted_act[number_3_4] - sorted_act[number_1_4] + 1e-10)
        return range_param.item()

    def compute_score(self, layer_data: Dict[str, Any]) -> float:
        """Compute quantile score for the layer"""
        tensor_data = torch.cat(layer_data['tensor']).view(-1).float()
        device = layer_data['device']
        score = QuantileAnalysisMethod.get_quantile_score(tensor_data, device)
        return score

    def get_hook(self) -> Callable:
        """Get hook function for collecting activation data."""
        def activation_hook(module, input_tensor, output_tensor, layer_name, stats_dict):
            if isinstance(input_tensor, tuple):
                input_tensor = input_tensor[0]

            # Flatten and sort the input tensor
            flattened = input_tensor.reshape(-1)
            sorted_tensor = torch.sort(flattened)[0]

            # Sample the tensor
            if sorted_tensor.numel() < self.sample_step:
                sampled = sorted_tensor
            else:
                sampled = sorted_tensor[self.sample_step // 2::self.sample_step].view(-1, 1)

            # Store data
            if layer_name not in stats_dict:
                stats_dict[layer_name] = {'tensor': [sampled.to('cpu')], 'device': input_tensor.device}
            else:
                stats_dict[layer_name]['tensor'].append(sampled.to('cpu'))

        return activation_hook

    def _matches(self, module: nn.Module) -> bool:
        return isinstance(
            module,
            (nn.Linear, nn.modules.linear.NonDynamicallyQuantizableLinear, nn.Conv2d),
        )


class StdAnalysisMethod(UnaryAnalysisMethod, AnalysisTargetMatcher):
    """Std 分析方法。"""

    @property
    def name(self) -> str:
        return "std"

    def compute_score(self, layer_data: Dict[str, Any]) -> float:
        """Compute std-based score for the layer"""
        abs_max = max(abs(layer_data['t_max']), abs(layer_data['t_min']))

        # 防止除零：如果标准差为0，返回abs_max或0
        std_value = layer_data['std']
        if std_value == 0:
            return abs_max.item() if abs_max > 0 else 0.0

        range_param = abs_max / std_value
        return range_param.item()

    def get_hook(self) -> Callable:
        def activation_hook(module, input_tensor, output_tensor, layer_name, stats_dict):
            if isinstance(input_tensor, tuple):
                input_tensor = input_tensor[0]

            tensor_float = input_tensor.float()
            hidden_dim = tensor_float.shape[-1]
            reshaped = tensor_float.reshape(-1, hidden_dim).detach()

            tensor_max = torch.max(reshaped, dim=0)[0]
            tensor_min = torch.min(reshaped, dim=0)[0]

            if layer_name not in stats_dict:
                stats_dict[layer_name] = {}

            # Store shift (center point)
            stats_dict[layer_name]['shift'] = (tensor_max + tensor_min) / 2

            # Update global max/min
            global_max = torch.max(reshaped)
            global_min = torch.min(reshaped)

            if 't_max' in stats_dict[layer_name]:
                stats_dict[layer_name]['t_max'] = torch.max(stats_dict[layer_name]['t_max'], global_max)
                stats_dict[layer_name]['t_min'] = torch.min(stats_dict[layer_name]['t_min'], global_min)
            else:
                stats_dict[layer_name]['t_max'] = global_max
                stats_dict[layer_name]['t_min'] = global_min

            # Update standard deviation
            tensor_std = torch.std(reshaped - stats_dict[layer_name]['shift'])
            if 'std' in stats_dict[layer_name]:
                stats_dict[layer_name]['std'] = torch.max(stats_dict[layer_name]['std'], tensor_std)
            else:
                stats_dict[layer_name]['std'] = tensor_std

        return activation_hook

    def _matches(self, module: nn.Module) -> bool:
        return isinstance(
            module,
            (nn.Linear, nn.modules.linear.NonDynamicallyQuantizableLinear, nn.Conv2d),
        )


class KurtosisAnalysisMethod(UnaryAnalysisMethod, AnalysisTargetMatcher):
    """Kurtosis 分析方法。"""

    def __init__(self, sample_step: int = 100):
        self.sample_step = sample_step

    @property
    def name(self) -> str:
        return "kurtosis"

    def compute_score(self, layer_data: Dict[str, Any]) -> float:
        """Compute quantile score for the layer"""
        tensor_data = torch.cat(layer_data['tensor']).view(-1).float()
        score = kurtosis(tensor_data)
        return score.item()

    def get_hook(self) -> Callable:
        def activation_hook(module, input_tensor, output_tensor, layer_name, stats_dict):
            if isinstance(input_tensor, tuple):
                input_tensor = input_tensor[0]

            # Flatten and sort the input tensor
            flattened = input_tensor.reshape(-1)
            sorted_tensor = torch.sort(flattened)[0]

            # Sample the tensor
            if sorted_tensor.numel() < self.sample_step:
                sampled = sorted_tensor
            else:
                sampled = sorted_tensor[self.sample_step // 2::self.sample_step].view(-1, 1)

            # Store data
            if layer_name not in stats_dict:
                stats_dict[layer_name] = {'tensor': [sampled.to('cpu')], 'device': input_tensor.device}
            else:
                stats_dict[layer_name]['tensor'].append(sampled.to('cpu'))

        return activation_hook

    def _matches(self, module: nn.Module) -> bool:
        return isinstance(
            module,
            (nn.Linear, nn.modules.linear.NonDynamicallyQuantizableLinear, nn.Conv2d),
        )


class AttentionMSEAnalysisMethod(BinaryAnalysisMethod, AnalysisTargetMatcher):
    """MSE 分析方法，需要模型适配器实现 AttentionMSEAnalysisInterface"""
    def __init__(self, adapter: object):
        if not isinstance(adapter, AttentionMSEAnalysisInterface):
            raise UnsupportedError(
                f'{adapter.__class__.__name__} does not implement AttentionMSEAnalysisInterface',
                action=f'Please ensure {adapter.__class__.__name__} inherits from AttentionMSEAnalysisInterface '
                       f'and implements the methods defined by the interface'
            )
        self.adapter = adapter
        self.attention_module_cls = adapter.get_attention_module_cls()

    @property
    def name(self) -> str:
        return "attention_mse"

    def compute_score(self, layer_data_before: Dict[str, Any], layer_data_after: Dict[str, Any]) -> float:
        # 使用 phase 区分：attn_output["float"] 与 attn_output["quant"] 为等长列表，对应元素同形状 2D tensor，逐对 MSE 取平均
        list_a = layer_data_before.get("attn_output") or []
        list_b = layer_data_after.get("attn_output") or []
        if not list_a or not list_b:
            # 报错未采集到完整的激活状态
            raise UnexpectedError("Missing activation data for MSE analysis.")
        losses = [torch.nn.functional.mse_loss(a, b) for a, b in zip(list_a, list_b)]
        return torch.stack(losses).mean().item()

    def get_hook(self) -> Callable:
        attention_output_extractor = self.adapter.get_attention_output_extractor()
        def activation_hook(module, input_tensor, output_tensor, layer_name, stats_dict):
            attention_output = attention_output_extractor(output_tensor)

            attention_output_float = attention_output.float()
            hidden_dim = attention_output_float.shape[-1]
            reshaped = attention_output_float.reshape(-1, hidden_dim).detach()

            if layer_name not in stats_dict:
                stats_dict[layer_name] = {"attn_output": []}

            stats_dict[layer_name]["attn_output"].append(reshaped.to("cpu"))

        return activation_hook

    def _matches(self, module: nn.Module) -> bool:
        return module.__class__.__name__ == self.attention_module_cls


class AnalysisMethodFactory:
    """Factory for creating analysis methods"""
    
    _methods = {
        'quantile': QuantileAnalysisMethod,
        'std': StdAnalysisMethod,
        'kurtosis': KurtosisAnalysisMethod,
        'attention_mse': AttentionMSEAnalysisMethod,
    }
    
    @classmethod
    def create_method(cls, method_name: str, **kwargs) -> LayerAnalysisMethod:
        """Create an analysis method by name"""
        if method_name not in cls._methods:
            supported = list(cls._methods.keys())
            raise ValueError(f"Unsupported analysis method: {method_name}. Supported methods: {supported}")
        
        method_class = cls._methods[method_name]
        return method_class(**kwargs)
    
    @classmethod
    def register_method(cls, method_name: str, method_class: type):
        """Register a new analysis method"""
        if not issubclass(method_class, LayerAnalysisMethod):
            raise TypeError("Method class must inherit from LayerAnalysisMethod")
        cls._methods[method_name] = method_class
    
    @classmethod
    def get_supported_methods(cls) -> List[str]:
        """Get list of supported method names"""
        return list(cls._methods.keys()) 


def kurtosis(x: torch.Tensor, dim=None, keepdim=False) -> float:
    """
    Compute the kurtosis of a tensor along a given dimension.
    """
    if dim is not None:
        mean = x.mean(dim=dim, keepdim=True)
        std = x.std(dim=dim, unbiased=False, keepdim=True)
    else:
        mean = x.mean()
        std = x.std(unbiased=False)
    z = (x - mean) / (std + 1e-10)
    kurt = (z.pow(4).mean(dim=dim, keepdim=keepdim) - 3)

    return kurt