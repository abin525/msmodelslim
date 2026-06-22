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

import torch
import torch.distributed as dist

from ..interface_hub import QuaRotInterface


def _get_longcat_expert_range(config):
    if hasattr(config, "num_experts") and isinstance(config.num_experts, int):
        expert_num = config.num_experts
    elif hasattr(config, "n_routed_experts") and isinstance(config.n_routed_experts, int):
        expert_num = config.n_routed_experts
    else:
        expert_num = 0
    if expert_num == 0 or not dist.is_initialized() or dist.get_world_size() <= 1:
        return 0, expert_num
    world_size = dist.get_world_size()
    n_local_experts = expert_num // world_size
    rank = dist.get_rank()
    start = rank * n_local_experts
    end = start + n_local_experts
    return start, end


def get_ln_fuse_map(config, num_layers=None):
    ln_linear_map = {}
    if num_layers is None:
        num_layers = config.num_layers

    expert_start, expert_end = _get_longcat_expert_range(config)
    for layer_idx in range(num_layers):
        for sub_index in [0, 1]:
            ln_linear_map[f"model.layers.{layer_idx}.input_layernorm.{sub_index}"] = [
                f"model.layers.{layer_idx}.self_attn.{sub_index}.q_a_proj",
                f"model.layers.{layer_idx}.self_attn.{sub_index}.kv_a_proj_with_mqa",
            ]
            ln_linear_map[f"model.layers.{layer_idx}.self_attn.{sub_index}.q_a_layernorm"] = [
                f"model.layers.{layer_idx}.self_attn.{sub_index}.q_b_proj"
            ]
            ln_linear_map[f"model.layers.{layer_idx}.self_attn.{sub_index}.kv_a_layernorm"] = [
                f"model.layers.{layer_idx}.self_attn.{sub_index}.kv_b_proj"
            ]
            ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm.{sub_index}"] = [
                f"model.layers.{layer_idx}.mlps.{sub_index}.gate_proj",
                f"model.layers.{layer_idx}.mlps.{sub_index}.up_proj",
            ]

        for expert_idx in range(expert_start, expert_end):
            ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm.1"].append(
                f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.up_proj"
            )

    ln_linear_map["model.norm"] = ["lm_head"]
    ln_linear_map[("model.mtp.enorm.m", "model.mtp.hnorm.m")] = ["model.mtp.eh_proj"]
    ln_linear_map["model.mtp.input_layernorm"] = [
        "model.mtp.self_attn.q_a_proj",
        "model.mtp.self_attn.kv_a_proj_with_mqa",
    ]
    ln_linear_map["model.mtp.self_attn.q_a_layernorm"] = ["model.mtp.self_attn.q_b_proj"]
    ln_linear_map["model.mtp.self_attn.kv_a_layernorm"] = ["model.mtp.self_attn.kv_b_proj"]
    ln_linear_map["model.mtp.post_attention_layernorm"] = [
        "model.mtp.transformer_layer.mlp.gate_proj",
        "model.mtp.transformer_layer.mlp.up_proj",
    ]
    return ln_linear_map


def get_rotate_map(config, block_size, num_layers=None):
    if num_layers is None:
        num_layers = config.num_layers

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

    pre_run = QuaRotInterface.RotatePair(left_rot={}, right_rot={"model.embed_tokens": rot})
    rot_pairs = {}
    expert_start, expert_end = _get_longcat_expert_range(config)

    left_rot = {}
    right_rot = {"lm_head": rot}
    for layer_idx in range(num_layers):
        for sub_index in [0, 1]:
            right_rot[f"model.layers.{layer_idx}.self_attn.{sub_index}.q_a_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.self_attn.{sub_index}.kv_a_proj_with_mqa"] = rot
            left_rot[f"model.layers.{layer_idx}.self_attn.{sub_index}.o_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlps.{sub_index}.gate_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlps.{sub_index}.up_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.mlps.{sub_index}.down_proj"] = rot

        for expert_idx in range(expert_start, expert_end):
            right_rot[f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.up_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.down_proj"] = rot

    right_rot["model.mtp.embed_tokens"] = rot
    right_rot["model.mtp.eh_proj"] = torch.block_diag(rot, rot)
    left_rot["model.mtp.eh_proj"] = rot
    right_rot["model.mtp.self_attn.q_a_proj"] = rot
    right_rot["model.mtp.self_attn.kv_a_proj_with_mqa"] = rot
    left_rot["model.mtp.self_attn.o_proj"] = rot
    right_rot["model.mtp.transformer_layer.mlp.gate_proj"] = rot
    right_rot["model.mtp.transformer_layer.mlp.up_proj"] = rot
    left_rot["model.mtp.transformer_layer.mlp.down_proj"] = rot
    rot_pairs["rot"] = QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)

    left_rot_b_proj = {}
    right_rot_b_proj = {}
    for layer_idx in range(num_layers):
        for sub_index in [0, 1]:
            left_rot_b_proj[f"model.layers.{layer_idx}.self_attn.{sub_index}.q_a_proj"] = rot_b_proj
            right_rot_b_proj[f"model.layers.{layer_idx}.self_attn.{sub_index}.q_b_proj"] = rot_b_proj
    left_rot_b_proj["model.mtp.self_attn.q_a_proj"] = rot_b_proj
    right_rot_b_proj["model.mtp.self_attn.q_b_proj"] = rot_b_proj
    rot_pairs["rot_b_proj"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_b_proj, right_rot=right_rot_b_proj
    )

    left_rot_uv = {}
    right_rot_uv = {}
    for layer_idx in range(num_layers):
        for sub_index in [0, 1]:
            left_rot_uv[f"model.layers.{layer_idx}.self_attn.{sub_index}.kv_b_proj"] = [
                torch.eye(config.qk_nope_head_dim, dtype=rot_uv.dtype, device=rot_uv.device),
                rot_uv,
            ]
            right_rot_uv[f"model.layers.{layer_idx}.self_attn.{sub_index}.o_proj"] = rot_uv
    left_rot_uv["model.mtp.self_attn.kv_b_proj"] = [
        torch.eye(config.qk_nope_head_dim, dtype=rot_uv.dtype, device=rot_uv.device),
        rot_uv,
    ]
    right_rot_uv["model.mtp.self_attn.o_proj"] = rot_uv
    rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(left_rot=left_rot_uv, right_rot=right_rot_uv)

    left_rot_kv_b_proj = {}
    right_rot_kv_b_proj = {}
    for layer_idx in range(num_layers):
        for sub_index in [0, 1]:
            left_rot_kv_b_proj[f"model.layers.{layer_idx}.self_attn.{sub_index}.kv_a_proj_with_mqa"] = [
                rot_kv_b_proj,
                torch.eye(
                    config.qk_rope_head_dim,
                    dtype=rot_kv_b_proj.dtype,
                    device=rot_kv_b_proj.device,
                ),
            ]
            right_rot_kv_b_proj[f"model.layers.{layer_idx}.self_attn.{sub_index}.kv_b_proj"] = rot_kv_b_proj
    left_rot_kv_b_proj["model.mtp.self_attn.kv_a_proj_with_mqa"] = [
        rot_kv_b_proj,
        torch.eye(
            config.qk_rope_head_dim,
            dtype=rot_kv_b_proj.dtype,
            device=rot_kv_b_proj.device,
        ),
    ]
    right_rot_kv_b_proj["model.mtp.self_attn.kv_b_proj"] = rot_kv_b_proj
    rot_pairs["rot_kv_b_proj"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_kv_b_proj,
        right_rot=right_rot_kv_b_proj,
    )

    rotate_matrix = {
        "rot": rot,
        "rot_b_proj": rot_b_proj,
        "rot_uv": rot_uv,
        "rot_kv_b_proj": rot_kv_b_proj,
    }
    return pre_run, rot_pairs, rotate_matrix
