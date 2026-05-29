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

from msmodelslim.ir.qal import QABCRegistry
from msmodelslim.ir import AutoFakeQuantLinear
from msmodelslim.utils.logging import logger_setter
from msmodelslim.ir.w8a8_static import W8A8StaticFakeQuantLinear
from .const import (
    int8_per_tensor_asym,
    int8_per_tensor_sym,
    int8_per_channel_compressible_sym,
)


@QABCRegistry.multi_register(
    dispatch_key=[
        (int8_per_tensor_asym, int8_per_channel_compressible_sym),
        (int8_per_tensor_sym, int8_per_channel_compressible_sym),  # 也以非对称量化表示
    ],
    abc_type=AutoFakeQuantLinear
)
@logger_setter()
class W8A8StaticCompressibleFakeQuantLinear(W8A8StaticFakeQuantLinear):
    pass