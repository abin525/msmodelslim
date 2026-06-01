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

from typing import Any, Dict, Tuple

from msmodelslim.processor.quarot import QuaRotInterface
from msmodelslim.utils.exception import UnsupportedError


def check_quarot_tie_word_embeddings(config, model_label: str) -> None:
    tie_emb = getattr(config, "tie_word_embeddings", False) or getattr(
        getattr(config, "text_config", None), "tie_word_embeddings", False
    )
    if tie_emb:
        raise UnsupportedError(
            f"{model_label} with tie_word_embeddings=True does not support QuaRot (rotation).",
            action="Remove 'quarot' from spec.process or use a model without tied embeddings.",
        )


def get_qwen3_vl_rotation_commands(config, block_size: int):
    rot = QuaRotInterface.get_rotate_command(
        size=config.text_config.hidden_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        block_size=block_size,
    )
    rot_uv = QuaRotInterface.get_rotate_command(
        size=config.text_config.head_dim,
        mode=QuaRotInterface.QuaRotMode.BLOCK_HADAMARD_SHIFTED,
        block_size=block_size,
    )
    return rot, rot_uv


def build_qwen3_vl_prerun_rotate_pair(config, rot) -> QuaRotInterface.RotatePair:
    left_rot = {}
    right_rot = {}

    right_rot["model.language_model.embed_tokens"] = rot
    left_rot["model.visual.merger.linear_fc2"] = rot

    if hasattr(config, "vision_config") and hasattr(config.vision_config, "deepstack_visual_indexes"):
        num_deepstack_layers = len(config.vision_config.deepstack_visual_indexes)
        for i in range(num_deepstack_layers):
            left_rot[f"model.visual.deepstack_merger_list.{i}.linear_fc2"] = rot

    return QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)


def add_language_model_self_attn_rotations(
    left_rot: Dict[str, Any],
    right_rot: Dict[str, Any],
    num_hidden_layers: int,
    rot,
) -> None:
    for layer_idx in range(num_hidden_layers):
        layer = f"model.language_model.layers.{layer_idx}.self_attn"
        right_rot[f"{layer}.q_proj"] = rot
        right_rot[f"{layer}.k_proj"] = rot
        right_rot[f"{layer}.v_proj"] = rot
        left_rot[f"{layer}.o_proj"] = rot


def add_language_model_dense_mlp_rotations(
    left_rot: Dict[str, Any],
    right_rot: Dict[str, Any],
    num_hidden_layers: int,
    rot,
) -> None:
    for layer_idx in range(num_hidden_layers):
        layer = f"model.language_model.layers.{layer_idx}.mlp"
        right_rot[f"{layer}.gate_proj"] = rot
        right_rot[f"{layer}.up_proj"] = rot
        left_rot[f"{layer}.down_proj"] = rot


def add_language_model_moe_rotations(
    left_rot: Dict[str, Any],
    right_rot: Dict[str, Any],
    num_hidden_layers: int,
    num_experts: int,
    rot,
) -> None:
    for layer_idx in range(num_hidden_layers):
        layer = f"model.language_model.layers.{layer_idx}.mlp"
        for expert_idx in range(num_experts):
            expert = f"{layer}.experts.{expert_idx}"
            right_rot[f"{expert}.gate_proj"] = rot
            right_rot[f"{expert}.up_proj"] = rot
            left_rot[f"{expert}.down_proj"] = rot
        right_rot[f"{layer}.gate"] = rot


def add_language_model_rot_uv_pair(
    rot_pairs: Dict[str, Any],
    rot_uv,
    num_hidden_layers: int,
) -> None:
    left_rot_uv = {}
    right_rot_uv = {}
    for layer_idx in range(num_hidden_layers):
        layer = f"model.language_model.layers.{layer_idx}.self_attn"
        left_rot_uv[f"{layer}.v_proj"] = rot_uv
        right_rot_uv[f"{layer}.o_proj"] = rot_uv

    rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(left_rot=left_rot_uv, right_rot=right_rot_uv)


def build_qwen3_vl_dense_rotate_map(config, block_size: int) -> Tuple[QuaRotInterface.RotatePair, Dict[str, Any]]:
    rot, rot_uv = get_qwen3_vl_rotation_commands(config, block_size)
    pre_run = build_qwen3_vl_prerun_rotate_pair(config, rot)

    rot_pairs = {}
    left_rot = {}
    right_rot = {}
    right_rot["lm_head"] = rot

    num_layers = config.text_config.num_hidden_layers
    add_language_model_self_attn_rotations(left_rot, right_rot, num_layers, rot)
    add_language_model_dense_mlp_rotations(left_rot, right_rot, num_layers, rot)

    rot_pairs["rot"] = QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)
    add_language_model_rot_uv_pair(rot_pairs, rot_uv, num_layers)
    return pre_run, rot_pairs


def build_qwen3_vl_moe_rotate_map(config, block_size: int) -> Tuple[QuaRotInterface.RotatePair, Dict[str, Any]]:
    rot, rot_uv = get_qwen3_vl_rotation_commands(config, block_size)
    pre_run = build_qwen3_vl_prerun_rotate_pair(config, rot)

    rot_pairs = {}
    left_rot = {}
    right_rot = {}
    right_rot["lm_head"] = rot

    text_config = config.text_config
    add_language_model_self_attn_rotations(left_rot, right_rot, text_config.num_hidden_layers, rot)
    add_language_model_moe_rotations(left_rot, right_rot, text_config.num_hidden_layers, text_config.num_experts, rot)

    rot_pairs["rot"] = QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)
    add_language_model_rot_uv_pair(rot_pairs, rot_uv, text_config.num_hidden_layers)
    return pre_run, rot_pairs
