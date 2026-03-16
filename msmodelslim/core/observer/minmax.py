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


from typing import Optional, Tuple, Union, List

import torch
from pydantic import BaseModel
from torch import distributed as dist, nn

from msmodelslim.utils.distributed import sync_base_operation
from msmodelslim.utils.exception import SpecError
from typing import Union, List, Literal #新增

class MinMaxObserverConfig(BaseModel):
    dim: Union[int, List[int]] = []
    keepdim: bool = False
    aggregation_type: Literal["max", "mean"] = "max" #新增


class MsMinMaxObserver(nn.Module):

    def __init__(self, config: MinMaxObserverConfig):
        super().__init__()
        self.config = config
        
        #新增=====起点=======
        # MAX聚合专用变量
        if self.config.aggregation_type == "max":                 
            self.min_val = None  # 存储历史最小值
            self.max_val = None  # 存储历史最大值
        # MEAN聚合专用变量
        else:
            self.min_sum = None  # 最小值累加和
            self.max_sum = None  # 最大值累加和
            self.batch_count = 0  # 已处理的batch数
            self.mean_min = None  #平均值
            self.mean_max = None
        #新增=====终点=======

    def update(self, x: torch.Tensor, sync: bool = False, group: Optional[dist.ProcessGroup] = None):
        
        #新增=====起点=======
        # 计算当前batch的统计值
        current_min = torch.amin(x, self.config.dim, self.config.keepdim)
        current_max = torch.amax(x, self.config.dim, self.config.keepdim)
        
        if self.config.aggregation_type == "max":
            # MAX聚合逻辑
            if self.min_val is None:
                self.min_val = current_min
            else:
                self.min_val = torch.min(self.min_val, current_min)
                
            if self.max_val is None:
                self.max_val = current_max
            else:
                self.max_val = torch.max(self.max_val, current_max)
        else:
            # MEAN聚合逻辑
            self.batch_count += 1
            if self.min_sum is None:
                self.min_sum = current_min
                self.max_sum = current_max
            else:
                self.min_sum = self.min_sum + current_min
                self.max_sum = self.max_sum + current_max
            self.mean_min = self.min_sum / self.batch_count
            self.mean_max = self.max_sum / self.batch_count
        #新增=====终点=======

        #新增=====起点=======
        if sync and dist.is_initialized():
            if self.config.aggregation_type == "max":
                # MAX聚合：同步全局最小/最大值
                sync_base_operation(self.min_val, op='min')
                sync_base_operation(self.max_val, op='max')
                
            else:
                # MEAN聚合：同步累加和与batch数量，然后重新计算平均值。(不用sync_base_operation函数的mean聚合是因为该方法分母为进程数量而不为batch数量)
                if self.min_sum is not None and self.max_sum is not None:
                    # 1. 同步min_sum和max_sum
                    temp_min_sum = self.min_sum.clone()
                    temp_max_sum = self.max_sum.clone()
                    sync_base_operation(temp_min_sum, op='sum')
                    sync_base_operation(temp_max_sum, op='sum')
                    
                    # 2. 同步batch_count
                    batch_count_tensor = torch.tensor(
                        [self.batch_count], 
                        device=x.device, 
                        dtype=torch.int64
                    )
                    sync_base_operation(batch_count_tensor, op='sum')
                    global_batch_count = batch_count_tensor.item()

                    # 3. 重新计算全局平均值
                    if global_batch_count > 0:
                        self.mean_min = temp_min_sum / global_batch_count
                        self.mean_max = temp_max_sum / global_batch_count
        #新增=====终点=======

    def reset(self):
        #新增=====起点=======
        if self.config.aggregation_type == "max":
            self.min_val = None
            self.max_val = None
        else:
            self.min_sum = None
            self.max_sum = None
            self.batch_count = 0
            self.mean_min = None
            self.mean_max = None
        #新增=====终点=======

    def get_min_max(self) -> Tuple[torch.Tensor, torch.Tensor]: 
        #新增=====起点=======
        if self.config.aggregation_type == "max":
            if self.min_val is None or self.max_val is None:
                raise SpecError(
                    "Trying to get stats but no any update_stats invoked,"
                    "maybe you are quantifying a moe expert, but this expert has never been activated.",
                    action="Please check your model and quant config.")
            return self.min_val, self.max_val
        else:
            if self.mean_min is None or self.mean_max is None:
                raise SpecError(
                    "Trying to get stats but no any update_stats invoked,"
                    "maybe you are quantifying a moe expert, but this expert has never been activated.",
                    action="Please check your model and quant config."
                )
            return self.mean_min, self.mean_max
        #新增=====终点=======


class MinMaxBlockObserverConfig(BaseModel):
    method: str = 'max'
    clip: float = 1.0


class MsMinMaxBlockObserver(nn.Module):

    def __init__(self, config: MinMaxBlockObserverConfig):
        super().__init__()
        self.config = config
        self.min_val = None
        self.max_val = None

    def update(
            self,
            x: torch.Tensor,
            sync: bool = True,
            group: Optional[dist.ProcessGroup] = None,
            shared_exp_axes=None # 用于指定需要共享指数（或缩放因子）的维度
    ):
        if self.config.method == "max":
            if shared_exp_axes is None:
                # 若未指定共享维度，则直接计算输入张量x的全局绝对值最大值
                self.max_val = torch.max(torch.abs(x))
            else:
                # 若指定了共享维度，需沿这些维度聚合计算最大值（用于生成共享的指数/缩放因子）
                self.max_val = x
                for axis in shared_exp_axes:
                    # 需沿当前维度取绝对值的最大值，keepdim=True保持维度结构
                    # 该操作会将指定维度上的所有元素聚合为一个最大值，实现跨该维度的统计量共享
                    self.max_val, _ = torch.max(torch.abs(self.max_val), dim=axis, keepdim=True)
                    # 乘以配置的裁剪系数，对最大值进行限制（避免异常值影响）
                    self.max_val = self.max_val * self.config.clip
        elif self.config.method == 'none':
            self.max_val = torch.abs(x) # 若方法为'none'，则直接记录每个元素的绝对值作为max_val
        self.min_val = self.max_val.clone() # min_val暂用max_val的副本
        
        if sync and dist.is_initialized():
            sync_base_operation(self.min_val, op='min')
            sync_base_operation(self.max_val, op='max')

    def reset(self):
        self.min_val = None
        self.max_val = None

    def get_min_max(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.min_val is None or self.max_val is None:
            raise SpecError(
                "Trying to get stats but no any update_stats invoked,"
                "maybe you are quantifying a moe expert, but this expert has never been activated.",
                action="Please check your model and quant config.")
        return self.min_val, self.max_val
