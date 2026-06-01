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

from typing import List

from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer

from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig
from msmodelslim.model.qwen3_vl.quarot_utils import build_qwen3_vl_dense_rotate_map
from msmodelslim.model.qwen3_vl.vl_shared import (
    Qwen3VLModelAdapterBase,
    begin_qwen3_vl_layerwise_init,
    build_qwen3_vl_dense_ln_fuse_map,
    build_qwen3_vl_dense_subgraph_configs,
    finish_qwen3_vl_layerwise_model_init,
)
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import logger_setter, get_logger


@logger_setter()
class Qwen3VLModelAdapter(Qwen3VLModelAdapterBase):  # pylint: disable=too-many-ancestors
    MODEL_PEDIGREE = "qwen3_vl"
    CALIB_MODEL_LABEL = "Qwen3-VL"
    CHECK_QUAROT_TIE = True
    DECODER_LAYER_CLS = Qwen3VLTextDecoderLayer
    DECODER_CONVERT_DTYPE = True

    def build_text_ln_fuse_map(self, text_config):
        return build_qwen3_vl_dense_ln_fuse_map(text_config)

    def build_rotate_map(self, config, block_size: int):
        return build_qwen3_vl_dense_rotate_map(config, block_size)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        try:
            from transformers import Qwen3VLForConditionalGeneration
        except ImportError as e:
            raise InvalidModelError(
                "Failed to import Qwen3VLForConditionalGeneration. Please install transformers with Qwen3-VL support.",
                action="pip install transformers==4.57.1",
            ) from e

        get_logger().info("Initializing Qwen3-VL model with v1 framework (layer-wise loading)...")
        global_torch_dtype = self.get_global_model_torch_dtype()
        origin_layers = begin_qwen3_vl_layerwise_init(self)

        get_logger().info("Loading vision encoder and first text decoder layer...")
        model = Qwen3VLForConditionalGeneration.from_pretrained(  # nosec B615
            self.model_path,
            config=self.config,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=global_torch_dtype,
            local_files_only=True,
            device_map="cpu",
            attn_implementation="eager",
        ).eval()

        finish_qwen3_vl_layerwise_model_init(self, model, origin_layers, target_dtype=global_torch_dtype, strict=False)
        return model

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        return build_qwen3_vl_dense_subgraph_configs(self.config.text_config.num_hidden_layers)
