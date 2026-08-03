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

from typing import Optional

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict
from pydantic import validate_call
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QDType, QStorage
from msmodelslim.utils.logging import logger_setter
from .base import AutoActQuantizer, AutoWeightQuantizer, QConfig, QScope


class LinearQConfig(BaseModel):
    act: QConfig = QConfig(
        dtype=QDType.FLOAT,
        scope=QScope.PER_TENSOR,
        symmetric=True,
        method="none"
    )
    weight: QConfig

    model_config = ConfigDict(extra="forbid")


@logger_setter()
class LinearQuantizer(nn.Module):

    @validate_call(config=dict(arbitrary_types_allowed=True))
    def __init__(self, config: LinearQConfig, layer_name: str = "", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        self.sync = False  # 默认不启用同步操作
        self.input_quantizer = AutoActQuantizer.from_config(config.act)
        self.weight_quantizer = AutoWeightQuantizer.from_config(config.weight)
        self.bias: Optional[nn.Parameter] = None
        self.q_weight: Optional[QStorage] = None

        # 激活值统计采集（debug 模式）
        self.layer_name = layer_name
        self._call_count = 0
        self._running_min = None
        self._running_max = None
        self._running_sum = None       # Σx
        self._running_sum_sq = None    # Σx²
        self._num_elements = 0

    def enable_sync(self):
        """启用同步操作，并递归启用所有子量化器的同步"""
        self.sync = True
        if hasattr(self.input_quantizer, 'enable_sync'):
            self.input_quantizer.enable_sync()
        if hasattr(self.weight_quantizer, 'enable_sync'):
            self.weight_quantizer.enable_sync()

    @validate_call(config=dict(arbitrary_types_allowed=True))
    def setup(self, linear: nn.Linear):
        self.weight = linear.weight
        self.bias = linear.bias
        self.weight_quantizer.init_weight(QStorage(QDType.FLOAT, value=linear.weight.detach()), self.bias)

        for hook_id, hook in linear._forward_pre_hooks.items():
            with_kwargs = hook_id in linear._forward_pre_hooks_with_kwargs
            self.register_forward_pre_hook(hook, with_kwargs=with_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.layer_name:
            self._collect_activation_stats(x)
        with QStorage.set_value_float_type(x.dtype):
            x = self.input_quantizer(x)
            weight = self.weight_quantizer(x)
        return F.linear(x, weight, self.bias)

    def _collect_activation_stats(self, x: torch.Tensor) -> None:
        """累积激活值的 min/max/Σx/Σx² 用于计算最终统计量。"""
        self._call_count += 1
        x_cpu = x.detach().cpu().to(torch.float32)
        cur_min = x_cpu.min().item()
        cur_max = x_cpu.max().item()
        cur_sum = x_cpu.sum().item()
        cur_sum_sq = (x_cpu ** 2).sum().item()
        n = x_cpu.numel()
        if self._running_min is None:
            self._running_min = cur_min
            self._running_max = cur_max
            self._running_sum = cur_sum
            self._running_sum_sq = cur_sum_sq
            self._num_elements = n
        else:
            self._running_min = min(self._running_min, cur_min)
            self._running_max = max(self._running_max, cur_max)
            self._running_sum += cur_sum
            self._running_sum_sq += cur_sum_sq
            self._num_elements += n

    def finalize_debug_stats(self) -> Optional[dict]:
        """计算最终统计量，返回 dict 或 None。"""
        if self._call_count == 0 or self._num_elements == 0:
            return None
        n = self._num_elements
        m1 = self._running_sum / n
        m2 = self._running_sum_sq / n
        var = m2 - m1 * m1
        std = var ** 0.5 if var > 0 else 0.0
        return {
            "min": self._running_min,
            "max": self._running_max,
            "mean": round(m1, 6),
            "std": round(std, 6),
            "var": round(var, 6),
            "num_elements": n,
        }

    def deploy(self):
        fake_quantizer = qir.AutoFakeQuantLinear.create(
            self.input_quantizer.get_q_param(),
            self.weight_quantizer.get_q_param(),
            self.weight_quantizer.get_q_storage(),
            self.bias
        )

        for hook in self._forward_pre_hooks.values():
            if isinstance(hook, qir.HookIR):
                fake_quantizer = hook.wrapper_module(fake_quantizer)

        return fake_quantizer

    def support_distributed(self) -> bool:
        """
        判断是否支持分布式
        通过检查 input_quantizer 和 weight_quantizer 是否都支持分布式来判断
        
        Returns:
            bool: 是否支持分布式
        """
        input_support = self.input_quantizer.support_distributed()
        weight_support = self.weight_quantizer.support_distributed()
        return input_support and weight_support

    def is_data_free(self) -> bool:
        """
        判断是否是data free场景
        通过检查 input_quantizer 和 weight_quantizer 是否都支持data free来判断
        
        Returns:
            bool: 是否是data free场景
        """
        return self.input_quantizer.is_data_free() and self.weight_quantizer.is_data_free()

    def validate_config(self):
        self.input_quantizer.validate_ext_config()
        self.weight_quantizer.validate_ext_config()
