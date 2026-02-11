#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
DeepSeek V3 MLA架构的QuaRot完整实现
展示如何处理复杂的MLA架构、MoE、Concat/Split等情况
"""

import torch
from msmodelslim.model.interface_hub import QuaRotInterface


def get_ln_fuse_map(config, num_hidden_layers=None):
    """
    DeepSeek V3的LayerNorm融合映射
    
    特殊点：
    1. MLA使用q_a_proj/q_b_proj和kv_a_proj/kv_b_proj
    2. MoE层的expert gate也需要融合
    3. MTP层有enorm/hnorm/eh_proj结构
    """
    ln_linear_map = {}
    if num_hidden_layers is None:
        num_hidden_layers = config.num_hidden_layers + 1  # +1 for MTP
    
    for layer_idx in range(num_hidden_layers):
        # 输入归一化 -> 第一层投影
        ln_linear_map[f"model.layers.{layer_idx}.input_layernorm"] = [
            f"model.layers.{layer_idx}.self_attn.q_a_proj",
            f"model.layers.{layer_idx}.self_attn.kv_a_proj_with_mqa"
        ]
        # q_a_layernorm -> q_b_proj
        ln_linear_map[f"model.layers.{layer_idx}.self_attn.q_a_layernorm"] = [
            f"model.layers.{layer_idx}.self_attn.q_b_proj"
        ]
        # kv_a_layernorm -> kv_b_proj
        ln_linear_map[f"model.layers.{layer_idx}.self_attn.kv_a_layernorm"] = [
            f"model.layers.{layer_idx}.self_attn.kv_b_proj"
        ]
        
        # FFN层：区分Dense和MoE
        if layer_idx < config.first_k_dense_replace:
            # Dense FFN
            ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] = [
                f"model.layers.{layer_idx}.mlp.gate_proj",
                f"model.layers.{layer_idx}.mlp.up_proj"
            ]
        else:
            # MoE FFN：包含所有expert
            routed_experts = [
                f"model.layers.{layer_idx}.mlp.experts.{i}.{proj}"
                for proj in ["gate_proj", "up_proj"]
                for i in range(config.n_routed_experts)
            ]
            shared_experts = [
                f"model.layers.{layer_idx}.mlp.shared_experts.{proj}"
                for proj in ["gate_proj", "up_proj"]
            ]
            expert_gate = [f"model.layers.{layer_idx}.mlp.gate"]
            ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] = (
                routed_experts + shared_experts + expert_gate
            )
    
    # 最终归一化
    ln_linear_map["model.norm"] = ['lm_head']
    
    # MTP层特殊结构：enorm和hnorm的concat输入到eh_proj
    mtp_idx = num_hidden_layers - 1
    ln_linear_map[(
        f"model.layers.{mtp_idx}.enorm",
        f"model.layers.{mtp_idx}.hnorm"
    )] = [f"model.layers.{mtp_idx}.eh_proj"]
    
    # MTP shared_head
    ln_linear_map[f"model.layers.{mtp_idx}.shared_head.norm"] = [
        f"model.layers.{mtp_idx}.shared_head.head"
    ]
    
    return ln_linear_map


def get_rotate_map(config, block_size, num_hidden_layers=None):
    """
    DeepSeek V3的旋转映射
    
    包含5种旋转对：
    1. rot: 主旋转（hidden_size）
    2. rot_b_proj: q_b_proj专用（q_lora_rank）
    3. rot_uv: V->O旋转（v_head_dim）
    4. rot_kv_b_proj: kv_b_proj专用（kv_lora_rank）
    
    特殊处理：
    - eh_proj的concat输入使用block_diag
    - kv_b_proj的split输出使用分段旋转
    - kv_a_proj_with_mqa的split输出使用分段旋转
    """
    if num_hidden_layers is None:
        num_hidden_layers = config.num_hidden_layers + 1
    
    # 创建5种旋转矩阵
    rot = QuaRotInterface.get_rotate_command(
        size=config.hidden_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        block_size=block_size,
    )
    rot_b_proj = QuaRotInterface.get_rotate_command(
        size=config.q_lora_rank,
        mode=QuaRotInterface.QuaRotMode.BLOCK_HADAMARD_SHIFTED,
        block_size=block_size,
    )
    rot_uv = QuaRotInterface.get_rotate_command(
        size=config.v_head_dim,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        block_size=block_size,
    )
    rot_kv_b_proj = QuaRotInterface.get_rotate_command(
        size=config.kv_lora_rank,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        block_size=block_size,
    )
    
    # 预运行旋转
    pre_run = QuaRotInterface.RotatePair(
        left_rot={},
        right_rot={"model.embed_tokens": rot}
    )
    
    # 主旋转
    left_rot = {}
    right_rot = {"lm_head": rot}
    
    for layer_idx in range(num_hidden_layers):
        # Attention第一层投影
        right_rot[f"model.layers.{layer_idx}.self_attn.q_a_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.self_attn.kv_a_proj_with_mqa"] = rot
        left_rot[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot
        
        # FFN层
        if layer_idx < config.first_k_dense_replace:
            # Dense FFN
            right_rot[f"model.layers.{layer_idx}.mlp.gate_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.up_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.mlp.down_proj"] = rot
        else:
            # MoE FFN：所有expert
            for i in range(config.n_routed_experts):
                right_rot[f"model.layers.{layer_idx}.mlp.experts.{i}.gate_proj"] = rot
                right_rot[f"model.layers.{layer_idx}.mlp.experts.{i}.up_proj"] = rot
                left_rot[f"model.layers.{layer_idx}.mlp.experts.{i}.down_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.shared_experts.gate_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.shared_experts.up_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.mlp.shared_experts.down_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.gate"] = rot
    
    # MTP层特殊处理
    mtp_idx = num_hidden_layers - 1
    right_rot[f"model.layers.{mtp_idx}.embed_tokens"] = rot
    
    # eh_proj的输入是enorm和hnorm的concat
    # 使用block_diag构建旋转矩阵
    right_rot[f"model.layers.{mtp_idx}.eh_proj"] = torch.block_diag(*[rot] * 2)
    left_rot[f"model.layers.{mtp_idx}.eh_proj"] = rot
    right_rot[f"model.layers.{mtp_idx}.shared_head.head"] = rot
    
    rot_pairs = {
        'rot': QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)
    }
    
    # rot_b_proj: q_a_proj <-> q_b_proj
    left_rot_b_proj = {}
    right_rot_b_proj = {}
    for layer_idx in range(num_hidden_layers):
        left_rot_b_proj[f"model.layers.{layer_idx}.self_attn.q_a_proj"] = rot_b_proj
        right_rot_b_proj[f"model.layers.{layer_idx}.self_attn.q_b_proj"] = rot_b_proj
    rot_pairs["rot_b_proj"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_b_proj, right_rot=right_rot_b_proj
    )
    
    # rot_uv: V->O旋转
    # 注意：kv_b_proj的输出被split，只有value部分参与
    left_rot_uv = {}
    right_rot_uv = {}
    for layer_idx in range(num_hidden_layers):
        # kv_b_proj输出split为key和value
        # key: qk_nope_head_dim (identity)
        # value: v_head_dim (rot_uv)
        left_rot_uv[f"model.layers.{layer_idx}.self_attn.kv_b_proj"] = [
            torch.eye(config.qk_nope_head_dim, dtype=rot_uv.dtype, device=rot_uv.device),
            rot_uv
        ]
        right_rot_uv[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot_uv
    rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_uv, right_rot=right_rot_uv
    )
    
    # rot_kv_b_proj: kv_a_proj_with_mqa <-> kv_b_proj
    # kv_a_proj_with_mqa的输出被split为compressed_kv和k_pe
    left_rot_kv_b_proj = {}
    right_rot_kv_b_proj = {}
    for layer_idx in range(num_hidden_layers):
        # split输出：compressed_kv和k_pe
        # compressed_kv: kv_lora_rank (rot_kv_b_proj)
        # k_pe: qk_rope_head_dim (identity)
        left_rot_kv_b_proj[f"model.layers.{layer_idx}.self_attn.kv_a_proj_with_mqa"] = [
            rot_kv_b_proj,
            torch.eye(config.qk_rope_head_dim, dtype=rot_kv_b_proj.dtype, device=rot_kv_b_proj.device)
        ]
        right_rot_kv_b_proj[f"model.layers.{layer_idx}.self_attn.kv_b_proj"] = rot_kv_b_proj
    rot_pairs["rot_kv_b_proj"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_kv_b_proj, right_rot=right_rot_kv_b_proj
    )
    
    rotate_matrix = {
        'rot': rot,
        'rot_b_proj': rot_b_proj,
        'rot_uv': rot_uv,
        'rot_kv_b_proj': rot_kv_b_proj
    }
    
    return pre_run, rot_pairs, rotate_matrix
