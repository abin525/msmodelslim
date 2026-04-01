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

from typing import List, Any, Generator

from torch import nn

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.processor.quarot import QuaRotInterface
from msmodelslim.utils.logging import logger_setter
from ..common.layer_wise_forward import generated_decoder_layer_visit_func, transformers_generated_forward_func
from ..default.model_adapter import DefaultModelAdapter
from ..interface_hub import ModelInfoInterface, ModelSlimPipelineInterfaceV0, ModelSlimPipelineInterfaceV1, \
    IterSmoothInterface, FlexSmoothQuantInterface, AdaptRotationInterface


def _is_qwen3_moe_sparse_layer(config, layer_idx: int) -> bool:
    mlp_only_layers = set(getattr(config, "mlp_only_layers", []) or [])
    decoder_sparse_step = getattr(config, "decoder_sparse_step", 1) or 1
    num_experts = getattr(config, "num_experts", 0)

    return (
        num_experts > 0
        and layer_idx not in mlp_only_layers
        and (layer_idx + 1) % decoder_sparse_step == 0
    )


def _can_enable_qwen3_moe_ov(config) -> bool:
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    v_out = config.num_key_value_heads * head_dim
    o_in = config.num_attention_heads * head_dim
    return v_out == o_in


@logger_setter()
class Qwen3MoeModelAdapter(DefaultModelAdapter,
                           ModelInfoInterface,
                           ModelSlimPipelineInterfaceV0,
                           ModelSlimPipelineInterfaceV1,
                           IterSmoothInterface,
                           FlexSmoothQuantInterface,
                           AdaptRotationInterface,
                           ):
    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return 'qwen3_moe'

    def get_hidden_dim(self):
        return self.config.hidden_size

    def load_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        return self._load_model(device)

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def handle_dataset_by_batch(self,
                                dataset: Any,
                                batch_size: int,
                                device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_batch_tokenized_data(calib_list=dataset,
                                              batch_size=batch_size,
                                              device=device)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        return self._load_model(device)

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(model)

    def generate_model_forward(self, model: nn.Module, inputs: Any,
                               ) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config = []
        enable_ov = _can_enable_qwen3_moe_ov(self.config)

        for layer_idx in range(self.config.num_hidden_layers):
            norm_linear_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj",
                ]
            )
            adapter_config.append(
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config,
                )
            )

            if enable_ov:
                ov_mapping_config = MappingConfig(
                    source=f"model.layers.{layer_idx}.self_attn.v_proj",
                    targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]
                )
                adapter_config.append(
                    AdapterConfig(
                        subgraph_type="ov",
                        mapping=ov_mapping_config,
                        extra_config={"group_method": "max"},
                    )
                )
        return adapter_config

    def get_ln_fuse_map(self):
        return {}, qwen3_moe_get_ln_fuse_map(self.config)

    def get_bake_names(self):
        return [], []

    def get_rotate_map(self, block_size):
        pre_run, rot_pairs, _, _ = qwen3_moe_get_rotate_map(self.config, block_size)
        return [pre_run], list(rot_pairs.values())


def qwen3_moe_get_ln_fuse_map(config):
    ln_linear_map = {}

    for layer_idx in range(config.num_hidden_layers):
        ln_linear_map[f"model.layers.{layer_idx}.input_layernorm"] = [
            f"model.layers.{layer_idx}.self_attn.q_proj",
            f"model.layers.{layer_idx}.self_attn.k_proj",
            f"model.layers.{layer_idx}.self_attn.v_proj",
        ]

        post_attn_ln = f"model.layers.{layer_idx}.post_attention_layernorm"
        if _is_qwen3_moe_sparse_layer(config, layer_idx):
            ln_linear_map[post_attn_ln] = [
                f"model.layers.{layer_idx}.mlp.experts.gate_up_proj",
                f"model.layers.{layer_idx}.mlp.gate",
            ]
        else:
            # Dense MLP
            ln_linear_map[post_attn_ln] = [
                f"model.layers.{layer_idx}.mlp.gate_proj",
                f"model.layers.{layer_idx}.mlp.up_proj",
            ]

    ln_linear_map["model.norm"] = ["lm_head"]
    return ln_linear_map


def qwen3_moe_get_rotate_map(config, block_size):
    rot = QuaRotInterface.get_rotate_command(
        size=config.hidden_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        block_size=block_size,
    )
    rot_uv = QuaRotInterface.get_rotate_command(
        size=getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
        mode=QuaRotInterface.QuaRotMode.BLOCK_HADAMARD_SHIFTED,
        block_size=block_size,
    )

    # pre run
    pre_right_rot = {
        "model.embed_tokens": rot
    }
    pre_run = QuaRotInterface.RotatePair(left_rot={}, right_rot=pre_right_rot)

    rot_pairs = {}

    left_rot = {}
    right_rot = {"lm_head": rot}

    for layer_idx in range(config.num_hidden_layers):
        right_rot[f"model.layers.{layer_idx}.self_attn.q_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.self_attn.k_proj"] = rot
        right_rot[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot
        left_rot[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot

        if _is_qwen3_moe_sparse_layer(config, layer_idx):
            right_rot[f"model.layers.{layer_idx}.mlp.experts.gate_up_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.mlp.experts.down_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.gate"] = rot
        else:
            right_rot[f"model.layers.{layer_idx}.mlp.gate_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.up_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.mlp.down_proj"] = rot

    rot_pairs["rot"] = QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)

    #  only enable when v_proj and o_proj dimensions align
    if _can_enable_qwen3_moe_ov(config):
        left_rot_uv = {}
        right_rot_uv = {}
        for layer_idx in range(config.num_hidden_layers):
            left_rot_uv[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot_uv
            right_rot_uv[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot_uv
        rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(
            left_rot=left_rot_uv,
            right_rot=right_rot_uv,
        )

    return pre_run, rot_pairs, rot, rot_uv
