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

import math
import torch
from pydantic import validate_call

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QABCRegistry, QDType, QStorage, QParam, QScope, QScheme
from msmodelslim.ir.api import quantize, dequantize
from msmodelslim.core.observer import MsMinMaxBlockObserver, MinMaxBlockObserverConfig
from msmodelslim.utils.logging import logger_setter
from msmodelslim.ir.utils import reshape_to_blocks, undo_reshape_to_blocks
from ..base import AutoWeightQuantizer, QConfig


@QABCRegistry.multi_register(
    dispatch_key=[
        (qir.mxfp4_per_block_sym, "fouroversix")
    ],
    abc_type=AutoWeightQuantizer
)
@logger_setter()
class WeightFouroverSixQuantizer(AutoWeightQuantizer):
    """
    FouroverSix量化器

    特点：
    1. 将模型量化到mxFP4格式
    2. 实现自适应块缩放机制：
       - 双路径评估：对每个数据块尝试两种缩放方案
         * 方案A: 将块内最大值缩放至FP4的最大值"6"
         * 方案B: 将块内最大值缩放至较小的值"4"
       - 智能择优：使用均方误差(MSE)衡量两种方案的量化误差，选择误差更小的方案
    3. 仅支持per-block量化
    """

    def __init__(self, config: QConfig):
        super().__init__()
        self.config = config
        self.axes = config.ext.get('axes', -1)
        minmax_config = MinMaxBlockObserverConfig(dim=0, keepdim=False)
        self.minmax_block_observer = MsMinMaxBlockObserver(minmax_config)
        self.block_size = config.dtype.mx_finfo.block_size
        self.w_q_param = QParam(
            scheme=QScheme(
                dtype=self.config.dtype,
                scope=self.config.scope,
                symmetric=self.config.symmetric,
            ),
            ext={
                    "scale": None,
                    "axes": self.axes,
                    "block_size": self.block_size
                },
        )
        self.w_q_storage: QStorage = None

    def forward(self, x=None) -> torch.Tensor:
        quantize_weight = self.w_q_storage.value
        axes = self.axes
        axes = [axes] if isinstance(axes, int) else axes
        axes = [x + quantize_weight.ndim if x < 0 else x for x in axes]
        quantize_weight, axes_, orig_shape, padded_shape = reshape_to_blocks(quantize_weight, axes, self.block_size)
        dequant_value = dequantize(QStorage(self.config.dtype, quantize_weight), self.w_q_param).value
        dequant_value = undo_reshape_to_blocks(dequant_value, padded_shape, orig_shape, axes)
        return dequant_value

    @validate_call(config=dict(arbitrary_types_allowed=True))
    def init_weight(self, weight: QStorage, bias: torch.Tensor = None) -> None:
        print(f"开始fouroversix算法", flush=True)
        weight_tensor = weight.value.detach()
        print(f"weight_tensor dype: {weight_tensor.shape}", flush=True)
        axes = self.axes
        axes = [axes] if isinstance(axes, int) else axes
        axes = [x + weight_tensor.ndim if x < 0 else x for x in axes]
        
        # 将权重张量重塑为块
        weight_tensor, axes, orig_shape, padded_shape = reshape_to_blocks(weight_tensor, axes, self.block_size)
        print(f"reshaped_weight dype: {weight_tensor.shape}, flush=True")
        
        # 获取重塑后的形状
        init_w_q_param = self.w_q_param
        max_per_block = weight_tensor.abs().max(axis=-1).values

        # 方案A: Scale to 6
        scale_a = max_per_block / 6.0
        scale_E_a = self.__nearest_neighbor_rounding_to_e8m0(scale_a)
        scale_E_a = scale_E_a.unsqueeze(-1) 
        q_param_a = init_w_q_param
        q_param_a.ext.update({'scale': scale_E_a})
        quantized_weights_a = quantize(QStorage(QDType.FLOAT, weight_tensor), q_param_a).value
        dequantized_weights_a = dequantize(QStorage(self.config.dtype, quantized_weights_a), q_param_a).value
        
        # 方案B: Scale to 4
        scale_b = max_per_block / 4.0
        scale_E_b = self.__nearest_neighbor_rounding_to_e8m0(scale_b)
        scale_E_b = scale_E_b.unsqueeze(-1) 
        q_param_b = init_w_q_param
        q_param_b.ext.update({'scale': scale_E_b})
        quantized_weights_b = quantize(QStorage(QDType.FLOAT, weight_tensor), q_param_b).value
        dequantized_weights_b = dequantize(QStorage(self.config.dtype, quantized_weights_b), q_param_b).value

        # # 逐块计算MSE, 选择MSE较小的方案
        # mse_a = torch.mean((weight_tensor - dequantized_weights_a) ** 2, dim=-1)
        # mse_b = torch.mean((weight_tensor - dequantized_weights_b) ** 2, dim=-1)
        # mask = mse_a <= mse_b

        # 逐块计算余弦相似度，选择余弦相似度更大的方案
        # 对最后一维做余弦相似度计算（保持 dim=-1 不变）
        cos_sim_a = torch.nn.functional.cosine_similarity(weight_tensor, dequantized_weights_a, dim=-1)
        cos_sim_b = torch.nn.functional.cosine_similarity(weight_tensor, dequantized_weights_b, dim=-1)

        # 选择相似度更高的那个方案（和原 MSE 选择逻辑等价：MSE小=相似度大）
        mask = cos_sim_a >= cos_sim_b

        # 计算选择缩放到4的比例
        print(f"=============计算选择缩放到4的占比=============")
        total_blocks = mask.numel()               # 总 block 数量
        num_selected_B = torch.sum(~mask).item()  # 选 B 的 block 数量
        ratio_B = num_selected_B / (total_blocks * 1.0)  # 选择 B 的比例
        percentage_B = ratio_B * 100
        print(f"选择缩放到4的比例为: {percentage_B}%", flush=True)

        mask = mask.unsqueeze(-1)
        selected_scale = torch.where(mask, scale_E_a, scale_E_b)
        mask = mask.expand(-1, -1, self.block_size)
        reshape_quantized_weights = torch.where(mask, quantized_weights_a, quantized_weights_b)
        quantized_weights = undo_reshape_to_blocks(reshape_quantized_weights, padded_shape, orig_shape, axes)
        self.w_q_param.ext.update({'scale': selected_scale})
        self.w_q_storage = QStorage(self.config.dtype, value=quantized_weights)

    def get_q_storage(self) -> QStorage:
        return self.w_q_storage

    def get_q_param(self) -> QParam:
        return self.w_q_param

    def __nearest_neighbor_rounding_to_e8m0(self, scale: torch.Tensor):
        """
        Tensor 版本：将 scale 通过尾数与 0.5 的大小比较进行最近邻舍入到 e8m0 格式
        e8m0 格式: 8位指数, 0位尾数 → 舍入到最接近的 2 的幂次
        
        Args:
            scale: 输入张量
            
        Returns:
            scale_rounded: 舍入后的 scale 张量
            scale_e: 对应的指数张量
        """
        # 小于等于 0 的位置强制设为 1（对应指数 0）
        mask_invalid = scale <= 0.0
        scale = torch.where(mask_invalid, torch.ones_like(scale), scale)

        log2_scale = torch.log2(scale)

        # 分离整数部分、尾数部分
        int_part = torch.floor(log2_scale)
        fractional_part = log2_scale - int_part

        # 1. 尾数 > 0.5 → 指数 +1
        # 2. 尾数 < 0.5 → 指数不变
        # 3. 尾数 == 0.5 → 奇数不变，偶数 +1
        scale_e = torch.empty_like(log2_scale)

        # 情况 1：>0.5
        cond1 = fractional_part > 0.5
        scale_e = torch.where(cond1, int_part + 1, scale_e)

        # 情况 2：<0.5
        cond2 = fractional_part < 0.5
        scale_e = torch.where(cond2, int_part, scale_e)

        # 情况 3：==0.5（银行家舍入：偶数进1，奇数不进）
        cond3 = fractional_part == 0.5
        even_int = (int_part % 2 == 0)
        scale_e = torch.where(cond3 & even_int,  int_part + 1, scale_e)
        scale_e = torch.where(cond3 & ~even_int, int_part,     scale_e)

        return scale_e