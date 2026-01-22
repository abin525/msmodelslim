#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

from typing import Optional

import math
import torch
from pydantic import validate_call

import msmodelslim.ir as qir
from msmodelslim.ir.api import quantize, dequantize, calculate_qparam
from msmodelslim.ir.qal import QABCRegistry, QDType, QStorage, QParam, QScope, QScheme
from msmodelslim.core.observer import MsMinMaxObserver, MinMaxObserverConfig
from msmodelslim.utils.logging import logger_setter
from ..base import AutoWeightQuantizer, QConfig
from msmodelslim import logger 

PERCDAMP_KEY = "percdamp"  # percdamp值配置key
PERCDAMP_DEFAULT = 0.01  # 默认percdamp值
BLOCK_SIZE_KEY = "block_size"  # blockSize值配置key
BLOCK_SIZE_DEFAULT = 128  # 默认blockSize值
GROUP_SIZE_KEY = "group_size"  # groupSize值配置key
GROUP_SIZE_DEFAULT = 256  # 默认groupSize值


def get_ext_value(config: Optional[QConfig], attrName: str, default):
    value = default
    if config is not None and config.ext is not None:
        temp = config.ext.get(attrName, default)
        if temp is not None:
            value = temp
    return value

def add_batch(self, input):
    if self.hessian is None:
        columns = input.shape[-1]
        self.hessian = torch.zeros((columns, columns), device=input.device)
    if len(input.shape) == 3:
        input = input.reshape((-1, input.shape[-1]))
    input = input.float()
    tmp = input.shape[0]
    self.hessian *= self.nsamples / (self.nsamples + tmp)
    self.nsamples += tmp
    input = math.sqrt(2 / self.nsamples) * input.float()
    self.hessian += input.t().matmul(input)

def calculate_hessian(self, weight_tensor: torch.Tensor) -> torch.Tensor:
    dead = torch.diag(self.hessian) == 0
    self.hessian[dead, dead] = 1
    weight_tensor[:, dead] = 0

    columns = weight_tensor.shape[1]

    # 添加阻尼
    damp = self.percdamp * torch.mean(torch.diag(self.hessian))
    diag = torch.arange(columns, device=weight_tensor.device)
    self.hessian[diag, diag] += damp

    # cholesky分解重构
    if "npu" in str(self.hessian.device):
        self.hessian = self.hessian.to("cpu")
        self.hessian = torch.linalg.cholesky(self.hessian)
        self.hessian = torch.cholesky_inverse(self.hessian)
        # 确保H为正定矩阵
        self.hessian += self.percdamp * torch.eye(columns)
        self.hessian = torch.linalg.cholesky(self.hessian, upper=True).to(weight_tensor.dtype)
        Hinv = self.hessian
        Hinv = Hinv.to(weight_tensor.device)
    else:
        self.hessian = torch.linalg.cholesky(self.hessian)
        self.hessian = torch.cholesky_inverse(self.hessian)
        # 确保H为正定矩阵
        self.hessian += self.percdamp * torch.eye(columns)
        self.hessian = torch.linalg.cholesky(self.hessian, upper=True).to(weight_tensor.dtype)
        Hinv = self.hessian
    return Hinv

@QABCRegistry.multi_register(
    dispatch_key=[
        (qir.int8_per_channel_sym, "gptq"),
        (qir.int8_per_channel_asym, "gptq"),
        (qir.int4_per_channel_sym, "gptq"),
        (qir.int4_per_channel_asym, "gptq")
    ], abc_type=AutoWeightQuantizer
)
@logger_setter()
class WeightPerChannelGPTQ(AutoWeightQuantizer):
    """
    Per-Channel GPPTQ量化器

    特点：
    1. 每个通道使用独立的量化参数（scale和offset）
    2. 使用GPTQ算法优化权重，减少量化误差
    3. 支持对称和非对称量化
    """

    def __init__(self, config: QConfig):
        super().__init__()
        self.config = config
        minmax_config = MinMaxObserverConfig(dim=0, keepdim=False)
        self.minmax_observer = MsMinMaxObserver(minmax_config)
        self.weight: Optional[QStorage] = None
        self.bias: Optional[torch.Tensor] = None
        self.w_q_param: Optional[QParam] = None
        self.w_q_storage: Optional[QStorage] = None
        self.hessian: torch.Tensor = None
        self.nsamples: float = 0
        self.percdamp = get_ext_value(self.config, PERCDAMP_KEY, PERCDAMP_DEFAULT)
        self.block_size = get_ext_value(self.config, BLOCK_SIZE_KEY, BLOCK_SIZE_DEFAULT)

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播：执行量化或返回反量化结果

        Args:
            x: 输入张量

        Returns:
            torch.Tensor: 反量化后的权重张量
        """
        # 添加
        add_batch(self, x.clone())
        return self.weight.value

    def is_data_free(self) -> bool:
        """
        GPTQ权重算法需要使用激活值计算hessian矩阵，因此需要返回False
        """
        return False

    @validate_call(config=dict(arbitrary_types_allowed=True))
    def init_weight(
        self, weight: QStorage, bias: Optional[torch.Tensor] = None
    ) -> None:
        self.weight = weight
        self.bias = bias

    def get_q_storage(self) -> QStorage:
        if self.w_q_storage is None:
            self.w_q_storage, self.w_q_param = self.gptq_per_channel_quantize()
        return self.w_q_storage

    def get_q_param(self) -> QParam:
        if self.w_q_param is None:
            self.w_q_storage, self.w_q_param = self.gptq_per_channel_quantize()
        return self.w_q_param
    
    def gptq_per_channel_quantize(self):
        """GPTQ量化单个线性层"""
        weight_tensor = self.weight.value
        # 计算w_q_param
        self.w_q_param = self.calculate_w_q_param()
        # 对海森矩阵进行分解重构
        Hinv = calculate_hessian(self, weight_tensor)

        # 分块处理
        columns = weight_tensor.shape[1]
        # w_q_param = None
        for block_idx in range(0, columns, self.block_size):
            end_idx = min(block_idx + self.block_size, columns)
            count = end_idx - block_idx
            start_idx = block_idx

            # 处理当前组
            block_weight = weight_tensor[:, start_idx:end_idx].clone()
            block_Hinv = Hinv[start_idx:end_idx, start_idx:end_idx]
            
            # 初始化量化误差
            block_quant_error = torch.zeros_like(block_weight)
            block_weight_dequant = torch.zeros_like(block_weight)

            # 量化当前组
            for idx in range(count):
                # 计算权重更新
                channel_weight = block_weight[:, idx].clone().unsqueeze(1)
                # 进行量化
                channel_weight_quant = quantize(self.weight.same_like(channel_weight.t()), self.w_q_param).T
                # 进行反量化
                channel_weight_dequant = dequantize(channel_weight_quant.T, self.w_q_param).T
                block_weight_dequant[:, idx] = channel_weight_dequant.value[:, 0]

                # 计算量化误差
                channel_quant_error = (channel_weight - channel_weight_dequant.value) / block_Hinv[idx, idx]
                block_weight[:, idx:] -= channel_quant_error.matmul(block_Hinv[idx, idx:].unsqueeze(0))
                block_quant_error[:, idx] = channel_quant_error[:, 0]

            # 更新权重数据
            weight_tensor[:, start_idx:end_idx] = block_weight_dequant
            weight_tensor[:, end_idx:] -= block_quant_error.matmul(Hinv[start_idx:end_idx,end_idx:])
        
        tmp_weight_tensor = self.weight.same_like(weight_tensor)
        w_q_storage = quantize(tmp_weight_tensor.T, self.w_q_param).T
        return w_q_storage, self.w_q_param
    
    def calculate_w_q_param(self) -> QParam:
        # 使用MinMax观察器计算权重的统计信息
        self.minmax_observer.update(self.weight.T.value)
        # 转置后更新，确保正确的维度
        min_val, max_val = self.minmax_observer.get_min_max()

        # 计算初始的量化参数（scale和offset）
        return calculate_qparam(
            min_val=min_val,
            max_val=max_val,
            q_dtype=QDType(self.config.dtype),
            q_scope=QScope(self.config.scope),
            symmetric=self.config.symmetric,
        )

@QABCRegistry.multi_register(
    dispatch_key=[
        (qir.int8_per_group_sym, "gptq"),
        (qir.int8_per_group_asym, "gptq"),
        (qir.int4_per_group_sym, "gptq"),
        (qir.int4_per_group_asym, "gptq")
    ], abc_type=AutoWeightQuantizer
)
@logger_setter()
class WeightPerGroupGPTQ(AutoWeightQuantizer):
    def __init__(self, config: QConfig):
        super().__init__()
        self.config = config
        minmax_config = MinMaxObserverConfig(dim=0, keepdim=False)
        self.minmax_observer = MsMinMaxObserver(minmax_config)
        self.weight: Optional[QStorage] = None
        self.bias: Optional[torch.Tensor] = None
        self.w_q_param: Optional[QParam] = None
        self.w_q_storage: Optional[QStorage] = None
        self.hessian: torch.Tensor = None
        self.nsamples: float = 0
        self.percdamp = get_ext_value(self.config, PERCDAMP_KEY, PERCDAMP_DEFAULT)
        self.block_size = get_ext_value(self.config, BLOCK_SIZE_KEY, BLOCK_SIZE_DEFAULT)
        self.group_size = get_ext_value(self.config, GROUP_SIZE_KEY, GROUP_SIZE_DEFAULT)

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播：执行量化或返回反量化结果

        Args:
            x: 输入张量

        Returns:
            torch.Tensor: 反量化后的权重张量
        """
        # 收集并合并激活值到hessian矩阵中
        add_batch(self, x.clone())
        return self.weight.value

    def is_data_free(self) -> bool:
        """
        GPTQ权重算法需要使用激活值计算hessian矩阵，因此需要返回False
        """
        return False

    @validate_call(config=dict(arbitrary_types_allowed=True))
    def init_weight(
        self, weight: QStorage, bias: Optional[torch.Tensor] = None
    ) -> None:
        self.weight = weight
        self.bias = bias

    def get_q_storage(self) -> QStorage:
        if self.w_q_storage is None:
            self.w_q_storage, self.w_q_param = self.gptq_per_group_quantize()
        return self.w_q_storage

    def get_q_param(self) -> QParam:
        if self.w_q_param is None:
            self.w_q_storage, self.w_q_param = self.gptq_per_group_quantize()
        return self.w_q_param
    
    def gptq_per_group_quantize(self):
        """GPTQ量化单个线性层"""
        weight_tensor = self.weight.value
        # 对海森矩阵进行分解重构
        Hinv = calculate_hessian(self, weight_tensor)

        # 分块处理
        columns = weight_tensor.shape[1]
        # w_q_param = None
        for start_idx in range(0, columns, self.block_size):
            end_idx = min(start_idx + self.block_size, columns)
            count = end_idx - start_idx

            # 处理当前组
            block_weight = weight_tensor[:, start_idx:end_idx].clone()
            block_Hinv = Hinv[start_idx:end_idx, start_idx:end_idx]
            
            # 初始化量化误差
            block_quant_error = torch.zeros_like(block_weight)
            block_weight_dequant = torch.zeros_like(block_weight)

            # 量化当前组
            for idx in range(count):
                # 计算权重更新
                channel_weight = block_weight[:, idx].clone().unsqueeze(1)
                # 计算分组权重参数
                channel_w_q_param = self.calculate_group_q_param(weight_tensor, start_idx + idx)
                # 进行量化
                channel_weight_quant = quantize(self.weight.same_like(channel_weight.t()), channel_w_q_param).T
                # 进行反量化
                channel_weight_dequant = dequantize(channel_weight_quant.T, channel_w_q_param).T
                block_weight_dequant[:, idx] = channel_weight_dequant.value[:, 0]

                # 计算量化误差
                channel_quant_error = (channel_weight - channel_weight_dequant.value) / block_Hinv[idx, idx]
                block_weight[:, idx:] -= channel_quant_error.matmul(block_Hinv[idx, idx:].unsqueeze(0))
                block_quant_error[:, idx] = channel_quant_error[:, 0]

            # 更新权重数据
            weight_tensor[:, start_idx:end_idx] = block_weight_dequant
            weight_tensor[:, end_idx:] -= block_quant_error.matmul(Hinv[start_idx:end_idx,end_idx:])
        
        tmp_weight_tensor = self.weight.same_like(weight_tensor)
        w_q_storage = quantize(tmp_weight_tensor.T, self.w_q_param).T
        return w_q_storage, self.w_q_param
    
    def calculate_group_q_param(self, weight_tensor:torch.Tensor, current_idx:int) -> QParam:
        if current_idx % self.group_size == 0:
            start_idx = current_idx // self.group_size
            end_idx = min(start_idx + self.block_size, weight_tensor.shape[1])
            group_weight_tensor = weight_tensor[:, start_idx:end_idx].clone()
            # 使用MinMax观察器计算权重的统计信息
            self.minmax_observer.reset()
            self.minmax_observer.update(group_weight_tensor.t())
            # 转置后更新，确保正确的维度
            min_val, max_val = self.minmax_observer.get_min_max()
            
            # 计算初始的量化参数（scale和offset）,对权重分组后，分组内部采用PER_CHANNEL进行量化
            group_q_param = calculate_qparam(
                min_val=min_val,
                max_val=max_val,
                q_dtype=QDType(self.config.dtype),
                q_scope=QScope.PER_CHANNEL,
                symmetric=self.config.symmetric,
            )
            self.add_q_param(group_q_param)
            return group_q_param
        else:
            group_idx = current_idx // self.group_size
            group_q_param = self.get_group_q_param(group_idx)
            # 对权重分组后，分组内部采用PER_CHANNEL进行量化
            group_q_param.scheme = QScheme(
                dtype=group_q_param.scheme.dtype,
                scope=QScope.PER_CHANNEL,
                symmetric=group_q_param.scheme.symmetric,
            )
            return group_q_param
    
    def add_q_param(self, channel_w_q_param:QParam):
        if self.w_q_param is None:
            self.w_q_param = QParam(
                scheme=QScheme(
                    dtype=channel_w_q_param.scheme.dtype,
                    scope=QScope.PER_GROUP, # 量化参数恢复成PER_GROUP
                    symmetric=channel_w_q_param.scheme.symmetric,
                ),
                ext={
                    "scale": channel_w_q_param.ext["scale"].clone(),
                    "offset": channel_w_q_param.ext["offset"].clone()
                }
            )
            self.w_q_param.ext["scale"] = self.w_q_param.ext["scale"].unsqueeze(1)
            self.w_q_param.ext["offset"] = self.w_q_param.ext["offset"].unsqueeze(1)
            self.w_q_param.ext["group_columns"] = 1
        else:
            self.w_q_param.ext["scale"] = torch.cat([self.w_q_param.ext["scale"], channel_w_q_param.ext["scale"].unsqueeze(1)], 1)
            self.w_q_param.ext["offset"] = torch.cat([self.w_q_param.ext["offset"], channel_w_q_param.ext["offset"].unsqueeze(1)], 1)
            self.w_q_param.ext["group_columns"] = self.w_q_param.ext["group_columns"] + 1
    
    
    def get_group_q_param(self, group_idx:int) -> QParam:
        return QParam(
        scheme=QScheme(
            dtype=self.w_q_param.scheme.dtype,
            scope=self.w_q_param.scheme.scope,
            symmetric=self.w_q_param.scheme.symmetric,
        ),
        ext={
            "scale": self.w_q_param.ext["scale"][:, group_idx],
            "offset": self.w_q_param.ext["offset"][:, group_idx]
        }
    )