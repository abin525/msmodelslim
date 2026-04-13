#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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

import os
from functools import lru_cache
from typing import Dict
from webbrowser import get

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from tqdm import tqdm

from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import get_valid_read_path, MAX_READ_FILE_SIZE_32G, json_safe_load

# TODO: 根据实际的index.json文件修改 WEIGHT_SCALE_INV；根据mtp层的实际前缀修改 MTP_PREFIX
# WEIGHT_SCALE_INV = '.weight_scale_inv'
WEIGHT_SCALE_INV = '.scale'
HF_HOOK = '_hf_hook'
MTP_PREFIX = 'mtp.0.'


def decode_fp4_special(
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    weight = weight.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float() * scale[:, None, :, None].float()
    return weight.flatten(2, 3).flatten(0, 1).bfloat16()


def decode_fp4_simple(
    packed_fp4_data: torch.Tensor,
    block_scales: torch.Tensor,
) -> torch.Tensor:
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed_fp4_data.device, dtype=torch.float32)

    # 解包
    uint8 = packed_fp4_data.view(torch.uint8)
    low = uint8 & 0x0F
    high = (uint8 >> 4) & 0x0F
    indices = torch.stack([low, high], dim=-1).flatten(-2)

    # 解码
    sign = 1.0 - 2.0 * ((indices >> 3) & 1).float()
    abs_idx = indices & 0x07
    values = sign * lut[abs_idx.long()]

    # 应用缩放 （block_size = 2048 / 128 = 16）
    scales_expanded = block_scales.to(torch.float32).repeat_interleave(32, dim=-1)  # (4096, 2048)
    result = (values * scales_expanded).to(torch.bfloat16)

    return result

# def weight_dequant(weight: torch.Tensor, scale: torch.Tensor, block_size: int = 128) -> torch.Tensor:
#     """
#     Dequantizes the given weight tensor using the provided scale tensor, efficiently handling cases where
#     `weight` is not a multiple of `block_size` by broadcasting `scale`.

#     Args:
#         weight (torch.Tensor): The quantized weight tensor of shape(M, N).
#         scale (torch.Tensor): The scale tensor of shape (M // block_size, N // block_size).
#         block_size (int, optional): The block size to use for dequantization. Defaults to 128.

#     Returns:
#         torch.Tensor: The dequantized weight tensor of the same shape as `weight`, converted to the default dtype.
#     """

#     # Get the original dimensions of weight
#     m, n = weight.shape

#     # Convert weight to float32 for calculations
#     weight = weight.to(torch.float32)

#     # Expand scale to match the weight tensor's shape
#     scale_expanded = scale.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)

#     # Trim scale_expanded to match weight's shape if necessary
#     scale_expanded = scale_expanded[:m, :n]

#     # Perform element-wise multiplication
#     weight *= scale_expanded

#     # Convert the output to the default dtype
#     weight = weight.to(torch.bfloat16)

#     return weight


@lru_cache(maxsize=1)
def get_inv_weight_map(model_path: str):
    model_index_path = os.path.join(model_path, "model.safetensors.index.json")
    model_index = json_safe_load(model_index_path)
    weight_map = model_index['weight_map']
    weight_map = {k.replace(WEIGHT_SCALE_INV, ''): v for k, v in weight_map.items() if WEIGHT_SCALE_INV in k}
    return weight_map


def get_inv_tensor(tensor_name, fp8_path, weight_map):
    file_name = weight_map[tensor_name]
    file_path = os.path.join(fp8_path, file_name)
    file_path = get_valid_read_path(file_path, 'safetensors', size_max=MAX_READ_FILE_SIZE_32G)
    
    # 自动检测设备类型
    if dist.is_initialized():
        if hasattr(torch, 'npu') and torch.npu.is_available():
            current_device_idx = torch.npu.current_device()
            device = f"npu:{current_device_idx}"
        elif hasattr(torch, 'cuda') and torch.cuda.is_available():
            current_device_idx = torch.cuda.current_device()
            device = f"cuda:{current_device_idx}"
        else:
            device = 'cpu'
    else:
        device = 'cpu'
    
    with safe_open(file_path, framework='pt', device=device) as f:
        return f.get_tensor(tensor_name + WEIGHT_SCALE_INV)


def get_real_name(name, prefix=''):
    return f'{prefix}.{name}' if prefix else name


def auto_convert_module_fp8_to_bf16(name: str, module: dict, model_path: str, mtp_layer_prefix: str = "model.layers.43."):
    weight_map = get_inv_weight_map(model_path)

    if not weight_map:
        return

    try:
        sub_weight_map = {
            get_real_name(sub_name, name).replace(mtp_layer_prefix, MTP_PREFIX).replace('.weight', ''):weight_map[get_real_name(sub_name, name).replace(mtp_layer_prefix, MTP_PREFIX).replace('.weight', '')]
            for sub_name in module
            if get_real_name(sub_name, name).replace(mtp_layer_prefix, MTP_PREFIX).replace('.weight', '') in weight_map
        }
        convert_module_fp8_to_bf16(name, module, model_path, weight_map=sub_weight_map, mtp_layer_prefix=mtp_layer_prefix)
    except KeyError:
        get_logger().warning(f'Safetensors files not match index.json, please check whether model is of bf16.')
        get_logger().warning(f'Skip fp8 to bf16.')


@torch.no_grad()
def convert_module_fp8_to_bf16(name: str,
                              module: dict,
                              model_path: str,
                              weight_map: Dict[str, str],
                              mtp_layer_prefix: str):
    with tqdm(total=len(weight_map), desc='fp8 to bf16') as bar:
        for ori_name, weight in module.items():
            real_name = get_real_name(ori_name, name)
            sub_name = real_name.replace(mtp_layer_prefix, MTP_PREFIX).replace('.weight', '')
            if sub_name not in weight_map:
                continue

            weight_dequant = decode_fp4_special if str(weight.dtype) == 'torch.float8_e4m3fn' else decode_fp4_simple

            scale = get_inv_tensor(sub_name, model_path, weight_map)
            module[ori_name] = weight_dequant(weight, scale.to(weight.device)).detach()
            weight.to('meta')
            bar.update(1)
