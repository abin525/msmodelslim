# -*- coding: utf-8 -*-
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
#
# Custom FP8 Implementation for Dynamic Cache (KV Cache)
#

import torch
import torch.nn as nn

from msmodelslim.ir.auto import AutoFakeQuantDynamicCache
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.ir.qal.qbase import QParam

from msmodelslim.ir.const import (
    fp8_e4m3_per_channel_sym,
    fp8_e4m3_per_tensor_sym
)
    
@QABCRegistry.multi_register(
    dispatch_key=[
        fp8_e4m3_per_channel_sym,
        fp8_e4m3_per_tensor_sym
    ],
    abc_type=AutoFakeQuantDynamicCache
)
class FakeQuantDynamicCacheFP8(AutoFakeQuantDynamicCache):
    def __init__(self, x_q_param: QParam):
        super().__init__()
        self.x_q_scheme = x_q_param.scheme
        
        scale_data = x_q_param.ext.get("scale")
        
        if scale_data is None:
            scale_data = torch.ones(1, dtype=torch.float32)
        elif not isinstance(scale_data, torch.Tensor):
            scale_data = torch.tensor(scale_data, dtype=torch.float32)
        else:
            scale_data = scale_data.to(dtype=torch.float32)

        self.kv_cache_scale = nn.Parameter(scale_data, requires_grad=False)
        
        self.kv_cache_offset = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x