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

import gc
from typing import List

from torch import nn
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
    Qwen3VLMoeTextDecoderLayer,
    Qwen3VLMoeTextSparseMoeBlock,
)

from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig
from msmodelslim.model.qwen3_vl.quarot_utils import build_qwen3_vl_moe_rotate_map
from msmodelslim.model.qwen3_vl.vl_shared import (
    Qwen3VLModelAdapterBase,
    begin_qwen3_vl_layerwise_init,
    build_qwen3_vl_moe_ln_fuse_map,
    build_qwen3_vl_moe_subgraph_configs,
    finish_qwen3_vl_layerwise_model_init,
)
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import logger_setter, get_logger

from .moe_utils import UnstackedQwen3VLMoeSparseMoeBlock


@logger_setter()
class Qwen3VLMoeModelAdapter(Qwen3VLModelAdapterBase):  # pylint: disable=too-many-ancestors
    MODEL_PEDIGREE = "qwen3_vl_moe"
    CALIB_MODEL_LABEL = "Qwen3-VL-MoE"
    DECODER_LAYER_CLS = Qwen3VLMoeTextDecoderLayer

    def build_text_ln_fuse_map(self, text_config):
        return build_qwen3_vl_moe_ln_fuse_map(text_config)

    def build_rotate_map(self, config, block_size: int):
        return build_qwen3_vl_moe_rotate_map(config, block_size)

    def _create_model_instance(self, model_cls) -> nn.Module:
        return model_cls.from_pretrained(
            self.model_path,
            config=self.config,
            trust_remote_code=self.trust_remote_code,
            torch_dtype="auto",
            local_files_only=True,
            device_map="cpu",
            attn_implementation="eager",
        ).eval()

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        try:
            from transformers import Qwen3VLMoeForConditionalGeneration
        except ImportError as e:
            raise InvalidModelError(
                "Failed to import Qwen3VLMoeForConditionalGeneration. "
                "Please install transformers with Qwen3-VL-MoE support.",
                action="pip install transformers==4.57.1",
            ) from e

        get_logger().info("Initializing Qwen3-VL-MoE model with v1 framework (layer-wise loading)...")
        origin_layers = begin_qwen3_vl_layerwise_init(self)

        get_logger().info("Loading vision encoder and first text decoder layer...")
        model = self._create_model_instance(Qwen3VLMoeForConditionalGeneration)

        finish_qwen3_vl_layerwise_model_init(self, model, origin_layers, strict=True)

        if self._is_moe_layer(0):
            get_logger().info("Layer 0 is a MoE layer, performing architecture adaptation...")
            self._convert_single_moe_layer(model.model.language_model.layers[0], 0)
            get_logger().info("Layer 0 architecture adaptation completed")

        return model

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        return build_qwen3_vl_moe_subgraph_configs(self.config.text_config)

    def _on_decoder_layer_loaded(self, decoder: nn.Module, layer_idx: int) -> None:
        if self._is_moe_layer(layer_idx):
            get_logger().info("Layer %d is a MoE layer, performing architecture adaptation...", layer_idx)
            self._convert_single_moe_layer(decoder, layer_idx)
            get_logger().info("Layer %d architecture adaptation completed", layer_idx)

    def _is_moe_layer(self, layer_idx: int) -> bool:
        if layer_idx in self.config.text_config.mlp_only_layers:
            return False
        return (layer_idx + 1) % self.config.text_config.decoder_sparse_step == 0

    def _convert_single_moe_layer(self, layer: nn.Module, layer_idx: int):
        original_moe_block = layer.mlp
        if not isinstance(original_moe_block, Qwen3VLMoeTextSparseMoeBlock):
            get_logger().warning(
                "Layer %d MLP is not a Qwen3VLMoeTextSparseMoeBlock, skipping conversion. Got: %s",
                layer_idx,
                type(original_moe_block),
            )
            return

        unstacked_moe_block = UnstackedQwen3VLMoeSparseMoeBlock(
            self.config.text_config, original_moe_block, copy_weights=False
        )
        unstacked_moe_block._transform_weights_from_original(original_moe_block, in_place=True)
        unstacked_moe_block.eval()
        layer.mlp = unstacked_moe_block
        del original_moe_block
        gc.collect()
