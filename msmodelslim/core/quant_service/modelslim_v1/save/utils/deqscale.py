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

import numpy as np
import torch


def deqscale2int64(scale: torch.Tensor) -> torch.Tensor:
    """
    将 float32 的 deq_scale 按 int32 二进制解释后转为 int64 存储，
    推理端可直接按 INT64 加载后再还原为 float32，提高权重加载效率。
    """
    print("deqscale to int64")
    scale = scale.cpu().numpy()
    scale = np.frombuffer(scale.tobytes(), dtype=np.int32).astype(np.int64)
    return torch.tensor(scale)


def deqscale2int64_by_dtype(scale: torch.Tensor, is_bf16: bool) -> torch.Tensor:
    """
    按 dtype 决定是否将 deq_scale 转为 INT64：bf16 时保持原样，否则转为 INT64。
    """
    if is_bf16:
        return scale
    return deqscale2int64(scale)
