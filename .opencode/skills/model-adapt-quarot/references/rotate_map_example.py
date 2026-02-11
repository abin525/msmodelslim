#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
QuaRot get_rotate_map 示例
展示如何实现旋转映射配置
"""

from typing import List, Tuple, Dict
from msmodelslim.model.interface_hub import QuaRotInterface


def get_rotate_map(self, block_size: int) -> Tuple[List, List]:
    """
    返回QuaRot旋转映射配置
    
    Args:
        block_size: Hadamard旋转块大小
        
    Returns:
        (pre_run_rotations, rotation_pairs)
    """
    # 创建旋转命令
    rot = QuaRotInterface.get_rotate_command(
        size=self.config.hidden_size,
        block_size=block_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
    )
    
    rot_uv = QuaRotInterface.get_rotate_command(
        size=self.get_head_dim(),
        block_size=block_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
    )
    
    # 1. 预运行旋转 - 对embedding
    pre_run_left: Dict[str, any] = {}
    pre_run_right: Dict[str, any] = {
        "model.embed_tokens": rot
    }
    pre_run = QuaRotInterface.RotatePair(
        left_rot=pre_run_left,
        right_rot=pre_run_right
    )
    
    # 2. 主旋转 - 对每层
    left_rot: Dict[str, any] = {}
    right_rot: Dict[str, any] = {
        "lm_head": rot
    }
    
    for layer_idx in range(self.config.num_hidden_layers):
        # 注意力层权重
        right_rot[f"model.layers.{layer_idx}.self_attn.q_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.self_attn.k_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot
        left_rot[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot
        
        # MLP层权重
        right_rot[f"model.layers.{layer_idx}.mlp.gate_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.mlp.up_proj"] = rot
        left_rot[f"model.layers.{layer_idx}.mlp.down_proj"] = rot
    
    rot_pairs = {
        'rot': QuaRotInterface.RotatePair(
            left_rot=left_rot,
            right_rot=right_rot
        )
    }
    
    # 3. UV旋转 - V->O特殊处理
    left_rot_uv: Dict[str, any] = {}
    right_rot_uv: Dict[str, any] = {}
    
    for layer_idx in range(self.config.num_hidden_layers):
        left_rot_uv[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot_uv
        right_rot_uv[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot_uv
    
    rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_uv,
        right_rot=right_rot_uv
    )
    
    return [pre_run], [pair for pair in rot_pairs.values()]
