#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
QuaRot基础实现示例
标准Decoder-only架构，无特殊结构
"""

from typing import List, Tuple, Dict
from msmodelslim.model.interface_hub import QuaRotInterface


def get_ln_fuse_map(config):
    """LayerNorm融合映射"""
    ln_linear_map = {}
    for layer_idx in range(config.num_hidden_layers):
        ln_linear_map[f"model.layers.{layer_idx}.input_layernorm"] = [
            f"model.layers.{layer_idx}.self_attn.q_proj",
            f"model.layers.{layer_idx}.self_attn.k_proj",
            f"model.layers.{layer_idx}.self_attn.v_proj",
        ]
        ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] = [
            f"model.layers.{layer_idx}.mlp.gate_proj",
            f"model.layers.{layer_idx}.mlp.up_proj",
        ]
    ln_linear_map["model.norm"] = ["lm_head"]
    return {}, ln_linear_map


def get_rotate_map(config, block_size):
    """
    旋转映射配置
    
    标准架构：每层包含
    - SelfAttention: q_proj, k_proj, v_proj -> o_proj
    - MLP: gate_proj, up_proj -> down_proj
    """
    rot = QuaRotInterface.get_rotate_command(
        size=config.hidden_size,
        block_size=block_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
    )
    rot_uv = QuaRotInterface.get_rotate_command(
        size=config.hidden_size // config.num_attention_heads,
        block_size=block_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
    )
    
    # 预运行旋转
    pre_run = QuaRotInterface.RotatePair(
        left_rot={},
        right_rot={"model.embed_tokens": rot}
    )
    
    # 主旋转
    left_rot = {}
    right_rot = {"lm_head": rot}
    
    for layer_idx in range(config.num_hidden_layers):
        # Attention层
        right_rot[f"model.layers.{layer_idx}.self_attn.q_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.self_attn.k_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot
        left_rot[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot
        
        # MLP层
        right_rot[f"model.layers.{layer_idx}.mlp.gate_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.mlp.up_proj"] = rot
        left_rot[f"model.layers.{layer_idx}.mlp.down_proj"] = rot
    
    rot_pairs = {
        'rot': QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)
    }
    
    # UV旋转：V->O
    left_rot_uv = {}
    right_rot_uv = {}
    for layer_idx in range(config.num_hidden_layers):
        left_rot_uv[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot_uv
        right_rot_uv[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot_uv
    rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_uv, right_rot=right_rot_uv
    )
    
    return pre_run, rot_pairs
