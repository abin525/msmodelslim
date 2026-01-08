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

import torch
import torch.nn as nn

from msmodelslim.ir.api import fake_quantize
from msmodelslim.ir.qal import QABCRegistry, QScheme, QScope, QDType, QParam, QStorage
from msmodelslim.utils.logging import logger_setter
from .auto import AutoFakeQuantActivation
from .const import int8_per_head_sym, fp8_e4m3_per_head_sym, fp8_e4m3_per_token_sym, int8_per_token_sym


@QABCRegistry.multi_register(
    dispatch_key=[
        int8_per_head_sym,
        fp8_e4m3_per_head_sym,
    ],
    abc_type=AutoFakeQuantActivation
)
@logger_setter()
class FakeQuantActivationPerHead(AutoFakeQuantActivation):
    """对称 per-head 伪量化/反量化。

    输入形状: (batch_size, num_head, seq_len, head_dim)，按第 1 维做 per-head。
    仅需 ext['scale']，忽略 offset。
    """

    def __init__(self, x_q_param: QParam):
        super().__init__()
        self.x_q_scheme = x_q_param.scheme

        scale = x_q_param.ext.get("scale")
        if scale is None:
            raise ValueError("`scale` is needed in ext but is missing for FakeQuantActivationPerHead")

        self.input_scale = nn.Parameter(scale, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 将 head 维（固定为索引 1）移动到最后一维，按每通道量化最后一维
        x_perm = x.movedim(1, -1)
        last_dim = x_perm.shape[-1]
        x_2d = x_perm.reshape(-1, last_dim)

        per_channel_scheme = QScheme(scope=QScope.PER_CHANNEL, dtype=self.x_q_scheme.dtype,
                                     symmetric=True)
        ext = {"scale": self.input_scale.data}

        x_q_param = QParam(scheme=per_channel_scheme, ext=ext)
        x_q_dq = fake_quantize(QStorage(QDType.FLOAT, x_2d), x_q_param)

        x_out = x_q_dq.value.reshape(x_perm.shape)
        x_out = x_out.movedim(-1, 1)
        return x_out


@QABCRegistry.multi_register(
    dispatch_key=[
        int8_per_token_sym,
        fp8_e4m3_per_token_sym,
    ],
    abc_type=AutoFakeQuantActivation
)
@logger_setter()
class FakeQuantActivationPerToken(AutoFakeQuantActivation):
    """对称 per-token 动态伪量化/反量化。

    输入形状: (batch_size, num_head, seq_len, head_dim)，按 token 维度（seq_len）动态计算量化参数。
    不需要静态scale，在forward中动态计算每个token的min/max并计算量化参数。
    """

    def __init__(self, x_q_param: QParam):
        super().__init__()
        self.x_q_scheme = x_q_param.scheme

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入形状: (B, H, S, D)
        # 按token维度计算min/max
        B, H, S, D = x.shape
        # 将x reshape为 (B*H*S, D)，每个token是一行
        x_reshaped = x.reshape(-1, D)
        # 计算每个token的min和max，dim=1表示按行（每个token）计算
        x_token_min = torch.amin(x_reshaped, dim=1, keepdim=True)
        x_token_max = torch.amax(x_reshaped, dim=1, keepdim=True)
        
        # 动态计算量化参数
        from msmodelslim.ir.api import calculate_qparam
        x_q_param = calculate_qparam(
            min_val=x_token_min.squeeze(1),  # (B*H*S,)
            max_val=x_token_max.squeeze(1),  # (B*H*S,)
            q_dtype=self.x_q_scheme.dtype,
            q_scope=QScope.PER_TOKEN,
            symmetric=True,
        )
        
        # 执行量化反量化
        x_q_dq = fake_quantize(QStorage(QDType.FLOAT, x_reshaped), x_q_param)
        
        # 恢复原始形状
        x_out = x_q_dq.value.reshape(B, H, S, D)
        return x_out
