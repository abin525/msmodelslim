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

from typing import Dict, List

import torch

from msmodelslim.core.graph.adapter_types import AdapterConfig, MappingConfig
from msmodelslim.processor.quarot import QuaRotInterface


def build_decoder_adapter_config(num_hidden_layers: int) -> List[AdapterConfig]:
    adapter_config = []
    for layer_idx in range(num_hidden_layers):
        adapter_config.extend([
            AdapterConfig(
                subgraph_type="norm-linear",
                mapping=MappingConfig(
                    source=f"model.layers.{layer_idx}.input_layernorm",
                    targets=[
                        f"model.layers.{layer_idx}.self_attn.k_proj",
                        f"model.layers.{layer_idx}.self_attn.q_proj",
                        f"model.layers.{layer_idx}.self_attn.v_proj",
                    ],
                ),
            ),
            AdapterConfig(
                subgraph_type="norm-linear",
                mapping=MappingConfig(
                    source=f"model.layers.{layer_idx}.post_attention_layernorm",
                    targets=[
                        f"model.layers.{layer_idx}.mlp.gate_proj",
                        f"model.layers.{layer_idx}.mlp.up_proj",
                    ],
                ),
            ),
            AdapterConfig(
                subgraph_type="ov",
                mapping=MappingConfig(
                    source=f"model.layers.{layer_idx}.self_attn.v_proj",
                    targets=[f"model.layers.{layer_idx}.self_attn.o_proj"],
                ),
                extra_config={"group_method": "max"},
            ),
            AdapterConfig(
                subgraph_type="up-down",
                mapping=MappingConfig(
                    source=f"model.layers.{layer_idx}.mlp.up_proj",
                    targets=[f"model.layers.{layer_idx}.mlp.down_proj"],
                ),
            ),
        ])
    return adapter_config


def build_decoder_ln_fuse_map(config) -> Dict[str, List[str]]:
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
    return ln_linear_map


def get_hidden_rotation(config, block_size, q_mode: str):
    if q_mode == "identity":
        return torch.eye(config.hidden_size, dtype=torch.float32)
    return QuaRotInterface.get_rotate_command(
        size=config.hidden_size,
        block_size=block_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
    )


def build_decoder_rotate_map(
    config,
    block_size,
    *,
    q_mode: str = "randomized_hadamard",
    h_mode: str = "legacy",
    quantize_attention: bool = True,
    head_dim: int,
):
    rot = get_hidden_rotation(config, block_size, q_mode)
    rot_uv = QuaRotInterface.get_rotate_command(
        size=head_dim,
        block_size=block_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        deterministic_walsh=h_mode == "deterministic_walsh",
    )

    pre_run = QuaRotInterface.RotatePair(left_rot={}, right_rot={"model.embed_tokens": rot})

    left_rot = {}
    right_rot = {"lm_head": rot}
    for layer_idx in range(config.num_hidden_layers):
        right_rot[f"model.layers.{layer_idx}.self_attn.q_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.self_attn.k_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot
        left_rot[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.mlp.gate_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.mlp.up_proj"] = rot
        left_rot[f"model.layers.{layer_idx}.mlp.down_proj"] = rot

    rot_pairs = {"rot": QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)}

    left_rot_uv = {}
    right_rot_uv = {}
    if quantize_attention:
        for layer_idx in range(config.num_hidden_layers):
            left_rot_uv[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot_uv
            right_rot_uv[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot_uv
    rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_uv,
        right_rot=right_rot_uv,
    )

    return pre_run, rot_pairs, rot, rot_uv
