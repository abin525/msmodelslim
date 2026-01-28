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

from typing import Type, Tuple
from collections import OrderedDict

import torch
import torch.nn as nn

from msmodelslim.ir.qal.qregistry import QFuncRegistry
from msmodelslim.ir.qal.qtypes import (
    Subgraph,
    NormLinearSubgraph,
    LinearLinearSubgraph,
    OVSubgraph,
    UpDownSubgraph,
    NonFusionSubgraph,
)
from msmodelslim.ir.non_fusion_smooth_quant_ir import Multiplier, NonFusionSmoothQuantHookIR
from ..common import (
    IterSmoothConfig,
    SmoothContext,
    IterSmoothScaleCalculator,
    SubgraphFusionFactory
)


def _find_module_name(model: nn.Module, target_module: nn.Module) -> str:
    for name, module in model.named_modules():
        if module is target_module:
            return name
    raise ValueError(f"Cannot find module name for {target_module}")


def _replace_linear_with_ir_module(
    model: nn.Module,
    linear_module: nn.Module,
    replacement_module: nn.Module
) -> None:
    """
    将模型中的 linear 模块替换为指定模块（如 MultipleInputSequential）。

    Args:
        model: 根模型
        linear_module: 要替换的 Linear 模块
        replacement_module: 替换后的模块（如 MultipleInputSequential(div, linear)）
    """
    linear_name = _find_module_name(model, linear_module)
    parent_tokens = linear_name.split(".")
    parent_name = ".".join(parent_tokens[:-1])
    relative_name = parent_tokens[-1]

    if parent_name:
        parent_module = model.get_submodule(parent_name)
    else:
        parent_module = model

    setattr(parent_module, relative_name, replacement_module)


@QFuncRegistry.register_api(dispatch_key=Tuple[Type[Subgraph], int])
def iter_smooth(subgraph: Subgraph, config: IterSmoothConfig, context: SmoothContext) -> None:
    """
    使用iter_smooth算法进行异常值抑制
    
    Args:
        subgraph: 应用iter_smooth算法的子图，支持以下类型：
            NormLinearSubgraph
            LinearLinearSubgraph
            OVSubgraph
            UpDownSubgraph
        config: IterSmooth算法配置
        context: 上下文，用于输入激活的smooth_scale，并记录权重的smooth_scale
        
    Returns:
        None: 无返回值
        
    """
    return QFuncRegistry.dispatch("iter_smooth",
                                  (type(subgraph), config.version),
                                  *(subgraph, config, context))


@torch.no_grad()
@QFuncRegistry.register(dispatch_key=(NonFusionSubgraph, 1), api_name="iter_smooth")
def iter_smooth_impl_non_fusion_linear(subgraph: Subgraph, config: IterSmoothConfig, context: SmoothContext):
    """
    按照 multiplier_attachment_flow.md 的处理流程实现 NonFusionSubgraph 的 iter_smooth
    
    流程：
    1. 计算 scales
    2. 创建 Multiplier 实例（mul_scale = 1/scales）
    3. 修改 linear 的 weight（weight * scales）
    4. 使用 MultipleInputSequential 包装 Multiplier 和 Linear
    5. 替换原模块
    """
    
    calculator = IterSmoothScaleCalculator(alpha=config.alpha, scale_min=config.scale_min)
    a_scale = context.a_smooth_scale

    if len(subgraph.linears) < 1:
        raise ValueError("NonFusionSubgraph must have at least one linear layer")

    # 步骤 1: 计算 scales
    if len(subgraph.linears) > 1:
        w_scale = []
        for linear in subgraph.linears:
            linear_weight = linear.weight
            stat = linear_weight.abs().max(dim=0, keepdim=True)[0]
            w_scale.append(stat)
        w_scale = torch.cat(w_scale, dim=0)
    else:
        w_scale = subgraph.linears[0].weight
    scales = calculator.compute_smooth_scale(a_scale, w_scale)

    model = getattr(context, "model", None)
    if model is None:
        raise ValueError("context.model is required for NonFusionSubgraph replacement")

    norm_module = Multiplier(torch.ones_like(a_scale).to(subgraph.linears[0].weight.device))
    shifts = {}
    subgraph.div = norm_module
    breakpoint()


    SubgraphFusionFactory.apply_fusion_to_subgraph(
        subgraph,
        scales={'scales': scales},
        shifts=shifts if shifts else None
    )
    # 步骤 4-5: 使用 MultipleInputSequential(div, linear) 替换原模块，通过 HookIR 创建
    breakpoint()
    hook_ir = NonFusionSmoothQuantHookIR(norm_module)
    breakpoint()
    for linear_module in subgraph.linears:
        replacement_module = hook_ir.wrapper_module(linear_module)
        breakpoint()
        _replace_linear_with_ir_module(model, linear_module, replacement_module)
        breakpoint()
    breakpoint()

@torch.no_grad()
@QFuncRegistry.register(dispatch_key=(OVSubgraph, 1), api_name="iter_smooth")
def iter_smooth_impl_ov(subgraph: Subgraph, config: IterSmoothConfig, context: SmoothContext) -> None:
    calculator = IterSmoothScaleCalculator(alpha=config.alpha, scale_min=config.scale_min)
    a_scale = context.a_smooth_scale
    w_scale = subgraph.o_proj.weight
    scales = calculator.compute_smooth_scale(a_scale, w_scale)
    o_scales, v_scales = calculator.compute_ov_scales(
        a_scale, w_scale, subgraph.num_attention_heads, subgraph.key_value_heads
    )
    shifts = {}
    if config.shift:
        shifts['o_shift'] = torch.mm(
            context.shift.unsqueeze(0), subgraph.o_proj.weight.data.clone().T
        ).squeeze(0)
        shifts['v_shift'] = context.shift * -1 * (1.0 / scales)
        if subgraph.v_proj.bias is not None:
            subgraph.v_proj.bias.mul_(1.0 / scales)
    SubgraphFusionFactory.apply_fusion_to_subgraph(
        subgraph,
        scales={'o_scales': o_scales, 'v_scales': v_scales},
        shifts=shifts if shifts else None
    )
    return


@torch.no_grad()
@QFuncRegistry.register(dispatch_key=(UpDownSubgraph, 1), api_name="iter_smooth")
def iter_smooth_impl_up_down(subgraph: Subgraph, config: IterSmoothConfig, context: SmoothContext) -> None:
    calculator = IterSmoothScaleCalculator(alpha=config.alpha, scale_min=config.scale_min)
    a_scale = context.a_smooth_scale
    w_scale = subgraph.down_proj.weight
    scales = calculator.compute_smooth_scale(a_scale, w_scale)
    shifts = {}
    if config.shift:
        shifts['down_shift'] = torch.mm(
            context.shift.unsqueeze(0), subgraph.down_proj.weight.data.clone().T
        ).squeeze(0)
        shifts['up_shift'] = context.shift * -1 * (1.0 / scales)
        if subgraph.up_proj.bias is not None:
            subgraph.up_proj.bias.mul_(1.0 / scales)
    SubgraphFusionFactory.apply_fusion_to_subgraph(
        subgraph,
        scales={'scales': scales},
        shifts=shifts if shifts else None
    )
    return


@torch.no_grad()
@QFuncRegistry.register(dispatch_key=(LinearLinearSubgraph, 1), api_name="iter_smooth")
def iter_smooth_impl_linear_linear(subgraph: Subgraph, config: IterSmoothConfig, context: SmoothContext) -> None:
    calculator = IterSmoothScaleCalculator(alpha=config.alpha, scale_min=config.scale_min)
    a_scale = context.a_smooth_scale
    w_scale = subgraph.linear2.weight
    scales = calculator.compute_smooth_scale(a_scale, w_scale)
    shifts = {}
    if config.shift:
        shifts['linear2_shift'] = torch.mm(
            context.shift.unsqueeze(0), subgraph.linear2.weight.data.clone().T
        ).squeeze(0)
        shifts['linear1_shift'] = context.shift * -1 * (1.0 / scales)
        if subgraph.linear1.bias is not None:
            subgraph.linear1.bias.mul_(1.0 / scales)
    SubgraphFusionFactory.apply_fusion_to_subgraph(
        subgraph,
        scales={'scales': scales},
        shifts=shifts if shifts else None
    )
    return


@torch.no_grad()
@QFuncRegistry.register(dispatch_key=(NormLinearSubgraph, 1), api_name="iter_smooth")
def iter_smooth_impl_norm_linear(subgraph: Subgraph, config: IterSmoothConfig, context: SmoothContext) -> None:    
    calculator = IterSmoothScaleCalculator(alpha=config.alpha, scale_min=config.scale_min)
    a_scale = context.a_smooth_scale
    w_scale = []
    for fc in subgraph.linears:
        fc_weight = fc.weight
        stat = fc_weight.abs().max(dim=0, keepdim=True)[0]
        w_scale.append(stat)
    w_scale = torch.cat(w_scale, dim=0)
    scales = calculator.compute_smooth_scale(a_scale, w_scale)
    shifts = {}
    if config.shift:
        linear_shifts = []
        for fc in subgraph.linears:
            linear_shift = torch.mm(
                context.shift.unsqueeze(0), fc.weight.data.clone().T
            ).squeeze(0)
            linear_shifts.append(linear_shift)
        shifts['linear_shifts'] = linear_shifts
        shifts['norm_shift'] = context.shift * -1 * (1.0 / scales)
        if subgraph.norm.bias is not None:
            subgraph.norm.bias.mul_(1.0 / scales)
    SubgraphFusionFactory.apply_fusion_to_subgraph(
        subgraph,
        scales={'scales': scales},
        shifts=shifts if shifts else None
    )
    return
