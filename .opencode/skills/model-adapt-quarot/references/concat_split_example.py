#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Concat和Split情况的处理示例
展示如何处理线性层的concat输入和split输出
"""

import torch
from msmodelslim.model.interface_hub import QuaRotInterface


def get_concat_rotation_example():
    """
    示例：处理Concat输入的情况
    
    场景：eh_proj的输入是enorm和hnorm输出的concat
    Z = concat(X, Y) @ W
    
    数学等价性：
    Z = concat(X@Q, Y@Q) @ (Q^T @ W)
      = concat(X, Y) @ block_diag(Q, Q) @ Q^T @ W
      = concat(X, Y) @ block_diag(Q, Q) @ block_diag(Q^T, Q^T) @ W
      = concat(X, Y) @ W
    
    因此右旋转矩阵应为block_diag(Q, Q)
    """
    base_rot = torch.randn(128, 128)  # 示例旋转矩阵
    
    # 方法1: 使用torch.block_diag
    concat_rot = torch.block_diag(base_rot, base_rot)
    
    # 方法2: 如果是n个相同部分
    n_parts = 2
    concat_rot_v2 = torch.block_diag(*([base_rot] * n_parts))
    
    return concat_rot


def get_split_rotation_example():
    """
    示例：处理Split输出的情况
    
    场景：kv_b_proj的输出被split为key和value两部分
    K, V = split(X @ W)
    
    数学等价性：
    K = (X @ Q) @ (Q^T @ W_K)
    V = (X @ Q) @ (Q^T @ W_V)
    
    但如果K和V需要不同的旋转：
    K = X @ W_K  (不旋转)
    V = (X @ Q) @ (Q^T @ W_V)
    
    则左旋转应分段设置
    """
    # 假设key维度512，value维度128
    key_dim = 512
    value_dim = 128
    
    # key不旋转（identity），value旋转
    rot_uv = torch.randn(value_dim, value_dim)
    
    # 分段旋转矩阵列表
    split_rot = [
        torch.eye(key_dim),      # key部分：identity
        rot_uv                    # value部分：旋转
    ]
    
    return split_rot


def get_rotate_map_with_concat_split(config, block_size):
    """
    完整示例：包含concat和split的旋转映射
    
    假设模型结构：
    - eh_proj: 输入是enorm和hnorm的concat
    - kv_b_proj: 输出split为key和value
    """
    rot = QuaRotInterface.get_rotate_command(
        size=config.hidden_size,
        block_size=block_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
    )
    rot_uv = QuaRotInterface.get_rotate_command(
        size=config.v_head_dim,
        block_size=block_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
    )
    rot_kv = QuaRotInterface.get_rotate_command(
        size=config.kv_lora_rank,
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
        # 标准注意力层
        right_rot[f"layers.{layer_idx}.self_attn.q_proj"] = rot
        left_rot[f"layers.{layer_idx}.self_attn.o_proj"] = rot
        
        # MLP层
        right_rot[f"layers.{layer_idx}.mlp.gate_proj"] = rot
        right_rot[f"layers.{layer_idx}.mlp.up_proj"] = rot
        left_rot[f"layers.{layer_idx}.mlp.down_proj"] = rot
        
        # Concat输入：eh_proj接收两个rot维度的concat
        # 使用block_diag
        right_rot[f"layers.{layer_idx}.eh_proj"] = torch.block_diag(rot, rot)
        left_rot[f"layers.{layer_idx}.eh_proj"] = rot
    
    rot_pairs = {
        'rot': QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)
    }
    
    # Split输出：kv_b_proj输出split为key和value
    left_rot_uv = {}
    right_rot_uv = {}
    for layer_idx in range(config.num_hidden_layers):
        # 分段旋转：key用identity，value用rot_uv
        left_rot_uv[f"layers.{layer_idx}.kv_b_proj"] = [
            torch.eye(config.qk_nope_head_dim),
            rot_uv
        ]
        right_rot_uv[f"layers.{layer_idx}.o_proj"] = rot_uv
    rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_uv, right_rot=right_uv
    )
    
    return pre_run, rot_pairs
