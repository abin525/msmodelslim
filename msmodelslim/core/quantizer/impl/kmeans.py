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
import torch.nn as nn
from pydantic import validate_call

import math
import time
import numpy as np
from ckmeans_1d_dp import ckmeans, ckmeans_mt

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QABCRegistry, QDType, QStorage, QParam, QScope, QScheme
from msmodelslim.utils.exception import SpecError
from msmodelslim.utils.logging import logger_setter
from ..base import AutoWeightQuantizer, QConfig


def verify(src_data, dec_data):
    """
    Compare the decompressed data with original data
    :param src_data: original data, numpy array
    :param dec_data: decompressed data, numpy array
    :return: max_diff, psnr, nrmse
    """
    data_range = torch.max(src_data) - torch.min(src_data)
    diff = src_data - dec_data
    max_diff = torch.max(abs(diff))
    #print("abs err={:.8G}".format(max_diff))
    mse = torch.mean(diff ** 2)
    nrmse = torch.sqrt(mse) / data_range
    psnr = 20 * torch.log10(data_range) - 10 * torch.log10(mse)
    return max_diff, psnr, nrmse


def quantize(tensor: QStorage, q_param: QParam) -> QStorage:
    scale = q_param.ext["scale"]
    offset = q_param.ext["offset"] if "offset" in q_param.ext else torch.zeros_like(scale)
    inplace = q_param.ext.get("inplace", False)
    input_tensor = tensor.value
    if inplace:
        input_tensor = input_tensor.div_(scale).add_(offset).round_()
    else:
        input_tensor = (input_tensor / scale + offset).round_()

    # int4与int8 input_tensor.clamp_范围不同
    q_dtype = q_param.scheme.dtype
    if q_dtype not in [QDType.INT4, QDType.INT8]:
        raise TypeError("q_param.scheme.dtype: {} is not in [QDType.INT4, QDType.INT8]".format(q_dtype))
    if q_dtype == QDType.INT4:
        quant_bitwidth = 4
    elif q_dtype == QDType.INT8:
        quant_bitwidth = 8
    else:
        raise ValueError("q_param.scheme.dtype must be INT4 or INT8")

    max_bound = 2 ** (quant_bitwidth - 1) - 1
    min_bound = -max_bound - 1
    input_tensor = input_tensor.clamp_(min=min_bound, max=max_bound)

    return tensor.same_like(input_tensor).to(q_dtype)


def quantize(tensor: QStorage, q_param: QParam) -> QStorage:
    scale = q_param.ext["scale"]
    offset = q_param.ext["offset"] if "offset" in q_param.ext else torch.zeros_like(scale)
    inplace = q_param.ext.get("inplace", False)
    input_tensor = tensor.value
    if inplace:
        input_tensor = input_tensor.div_(scale).add_(offset).round_()
    else:
        input_tensor = (input_tensor / scale + offset).round_()

    # int4与int8 input_tensor.clamp_范围不同
    q_dtype = q_param.scheme.dtype
    if q_dtype not in [QDType.INT4, QDType.INT8]:
        raise TypeError("q_param.scheme.dtype: {} is not in [QDType.INT4, QDType.INT8]".format(q_dtype))
    if q_dtype == QDType.INT4:
        quant_bitwidth = 4
    elif q_dtype == QDType.INT8:
        quant_bitwidth = 8
    else:
        raise ValueError("q_param.scheme.dtype must be INT4 or INT8")

    max_bound = 2 ** (quant_bitwidth - 1) - 1
    min_bound = -max_bound - 1
    input_tensor = input_tensor.clamp_(min=min_bound, max=max_bound)

    return tensor.same_like(input_tensor).to(q_dtype)

class QuantizerLUT(nn.Module):
    def __init__(self, bits, lut_len=-1):
        super().__init__()
        self.bits = bits
        
        if lut_len > 0:
            self.lut_len = torch.tensor(lut_len)
            # print(f"lut len: {self.lut_len}, bits: {np.log2(lut_len)}")
        else:
            self.lut_len = torch.tensor(2 ** bits)

        # kmeans for each block with a size of (128, 256)
        self.rows_per_group = 128
        self.cols_per_group = 256
        self.int8 = True  # quantize lut to int8

    def match_table(self, x, luts):
        err = np.full_like(x, np.inf)
        xq = np.zeros_like(x)
        # key = np.zeros_like(x)

        for idx in range(len(luts)):
            cur_lut = luts[idx]
            cur_err = np.abs(x - cur_lut)
            mask = (cur_err < err)
            err[mask] = cur_err[mask]
            xq[mask] = cur_lut
            # key[mask] = idx
        return xq

    def quant(self, x, H, cores=32):
        # per-channel int8 quantization
        if self.int8:
            xmax = torch.abs(x).max(dim=-1, keepdim=True)[0]
            scales = xmax / 127
            x = (x / scales).clip(min=-127, max=127)
        else:
            scales = None

        # init numpy arrays
        x_np = x.cpu().numpy()
        energy_np = H.diag().cpu().numpy()
        xq_np = np.zeros_like(x_np)

        x_total = np.zeros((math.ceil(x.shape[0]/self.rows_per_group)*math.ceil(x.shape[1]/self.cols_per_group), self.rows_per_group*self.cols_per_group))
        e_total = np.zeros_like(x_total)
        # per-block kmeans
        for i1 in range(0, x.shape[0], self.rows_per_group):
            i2 = min(i1 + self.rows_per_group, x.shape[0])
            for j1 in range(0, x.shape[1], self.cols_per_group):
                j2 = min(j1 + self.cols_per_group, x.shape[1])
                idx = i1//self.rows_per_group*math.ceil(x.shape[1]/self.cols_per_group)+j1//self.cols_per_group
                x_total[idx] = x_np[i1:i2, j1:j2].flatten()
                e_total[idx] = np.tile(energy_np[j1:j2], i2-i1)
                
        # weighted kmeans
        res = ckmeans_mt(x_total, k=self.lut_len.item(), y=e_total, cores=cores)
        # res = ckmeans(x_block, k=self.lut_len.item(), y=energy_block)
        centers = res.centers

        # round centers to int8
        if self.int8:
            centers = np.round(centers).clip(min=-127, max=127)

        for i1 in range(0, x.shape[0], self.rows_per_group):
            i2 = min(i1 + self.rows_per_group, x.shape[0])
            for j1 in range(0, x.shape[1], self.cols_per_group):
                j2 = min(j1 + self.cols_per_group, x.shape[1])
                idx = i1//self.rows_per_group*math.ceil(x.shape[1]/self.cols_per_group)+j1//self.cols_per_group

                # map to the nearest centers (todo: use gptq)
                xq_block = self.match_table(x_total[idx], centers[idx])

                # copy to xq_np
                xq_np[i1:i2, j1:j2] = xq_block.reshape(i2-i1, j2-j1)
        
        xq = torch.from_numpy(xq_np).to(x)

        return xq, scales


@QABCRegistry.multi_register(
    dispatch_key=[
        (qir.int8_per_channel_compressible_sym, "kmeans"),  # 注册为int8对称per-channel KMeans量化器
    ],
    abc_type=AutoWeightQuantizer
)
@logger_setter(__name__)
@logger_setter(__name__)
class WeightPerChannelKmeans(AutoWeightQuantizer):
    """
    Per-Channel Kmeans-LUT量化器

    特点：
    1. 每个通道使用独立的量化参数（scale和offset）
    3. 支持对称和非对称量化
    """

    def __init__(self, config: QConfig):
        super().__init__()

        self.config = config

        # 初始化成员变量
        self.weight: Optional[QStorage] = None  # 原始权重
        self.bias: Optional[torch.Tensor] = None  # 偏置项
        self.w_q_param: Optional[QParam] = None  # 量化参数
        self.w_q_storage: Optional[QStorage] = None  # 量化后的权重存储
        self.is_quantized = False  # 标记是否已完成量化
        
        self.quantizer = QuantizerLUT(self.config.ext['wbits'], lut_len=self.config.ext['lut_len'])

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播：执行量化或返回反量化结果

        Args:
            x: 输入张量

        Returns:
            torch.Tensor: 权重张量
        """
        
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
        tmp = x.shape[0]

        if len(x.shape) == 3:
            x = x.reshape((-1, x.shape[-1]))
        x = x.t()
        self.inp = x
        # print(f"x shape: {x.shape}")
       
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        x = math.sqrt(2 / self.nsamples) * x.float()
        self.H += x.matmul(x.t())

        # 返回权重（用于推理）
        return self.weight.value


    @validate_call(config=dict(arbitrary_types_allowed=True))
    def init_weight(self, weight: QStorage, bias: Optional[torch.Tensor] = None) -> None:
        """
        初始化权重和偏置

        Args:
            weight: 待量化的权重张量
            bias: 偏置项（可选）
        """
        self.weight = weight
        self.bias = bias

        self.dev = self.weight.value.device
        
        self.rows = self.weight.value.shape[0]
        self.columns = self.weight.value.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0

    
    def cal_q_para_storage(self) -> None:
        W = self.weight.value.data.clone()
        W = W.float()
        tick = time.time()

        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        YQ, scales = self.quantizer.quant(W, H, self.config.ext['kmeans_thread'])
        # print(f"threads: {self.config.ext['kmeans_thread']}")
        # print(f"YQ shape: {YQ.shape}, dtype: {YQ.dtype}")
        # print(f"Scales shape: {scales.shape}, dtype: {scales.dtype}")

        # per-channel int8 dequantization
        Q = YQ * scales
        YQ = YQ.type(torch.int8)
        # print(f"YQ shape: {YQ.shape}, dtype: {YQ.dtype}")
        # print(f"Scales shape: {scales.shape}, dtype: {scales.dtype}")

        #torch.cuda.synchronize()
        torch.npu.synchronize()
        # print('time %.2f' % (time.time() - tick))

        self.w_q_param = QParam(
                            scheme=QScheme(
                                dtype=QDType.INT8,
                                scope=QScope.PER_CHANNEL_COMPRESSIBLE,
                                symmetric=True,
                            ),
                            ext={
                                "scale": scales.squeeze(),
                            }
                        )
        self.w_q_storage = QStorage(dtype=self.w_q_param.scheme.dtype, value=YQ)

        Q = Q.reshape(self.weight.value.shape).to(self.weight.value.dtype)

        # out1 = torch.matmul(W, self.inp)
        # out2 = torch.matmul(Q, self.inp)
        # print("output error:", torch.mean(torch.abs(out2 - out1)))
        # print("output nrmse:", verify(out1, out2)[-1])
        # print("weight nrmse:", verify(W, Q)[-1], '\n')



    def get_q_storage(self) -> QStorage:
        """
        获取量化后的权重存储

        Returns:
            QStorage: 量化后的权重存储

        Raises:
            SpecError: 如果还未执行量化
        """
        if self.w_q_storage is None:
            self.cal_q_para_storage()

        return self.w_q_storage

    def get_q_param(self) -> QParam:
        """
        获取量化参数

        Returns:
            QParam: 量化参数（包含scale和offset）

        Raises:
            SpecError: 如果还未执行量化
        """
        if self.w_q_param is None:
            self.cal_q_para_storage()

        return self.w_q_param
