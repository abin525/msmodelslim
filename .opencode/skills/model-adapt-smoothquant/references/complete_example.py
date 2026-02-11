#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
SmoothQuant 完整适配器扩展示例
在基础适配器上添加SmoothQuant支持
"""

from typing import List, Any, Generator, Dict
from torch import nn
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph.adapter_types import AdapterConfig, MappingConfig
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    transformers_generated_forward_func
)
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.interface_hub import (
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    SmoothQuantInterface,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
)
from msmodelslim.utils.logging import logger_setter


@logger_setter()
class MyModelWithSmoothQuantAdapter(TransformersModel,
                                    ModelInfoInterface,
                                    ModelSlimPipelineInterfaceV1,
                                    SmoothQuantInterface,
                                    IterSmoothInterface,
                                    FlexSmoothQuantInterface):
    """
    支持SmoothQuant的模型适配器
    """

    # ========== ModelInfoInterface ==========
    
    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return "my_model"

    def get_head_dim(self) -> int:
        if hasattr(self.config, "head_dim"):
            return self.config.head_dim
        return self.config.hidden_size // self.config.num_attention_heads

    def get_hidden_dim(self) -> int:
        return self.config.hidden_size

    def get_num_attention_heads(self) -> int:
        return self.config.num_attention_heads

    def get_lm_head(self) -> str:
        return "lm_head"

    def get_pre_head_layernorm(self) -> str:
        return "model.norm"

    def get_embedding(self) -> str:
        return "model.embed_tokens"

    # ========== ModelSlimPipelineInterfaceV1 ==========
    
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        return self._load_model(device)

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(model)

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)

    # ========== SmoothQuantInterface ==========
    
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """SmoothQuant子图配置"""
        adapter_config = []
        
        for layer_idx in range(self.config.num_hidden_layers):
            # Norm-Linear 1
            adapter_config.append(AdapterConfig(
                subgraph_type="norm-linear",
                mapping=MappingConfig(
                    source=f"model.layers.{layer_idx}.input_layernorm",
                    targets=[
                        f"model.layers.{layer_idx}.self_attn.q_proj",
                        f"model.layers.{layer_idx}.self_attn.k_proj",
                        f"model.layers.{layer_idx}.self_attn.v_proj",
                    ]
                )
            ))
            
            # Norm-Linear 2
            adapter_config.append(AdapterConfig(
                subgraph_type="norm-linear",
                mapping=MappingConfig(
                    source=f"model.layers.{layer_idx}.post_attention_layernorm",
                    targets=[
                        f"model.layers.{layer_idx}.mlp.gate_proj",
                        f"model.layers.{layer_idx}.mlp.up_proj",
                    ]
                )
            ))
            
            # OV
            adapter_config.append(AdapterConfig(
                subgraph_type="ov",
                mapping=MappingConfig(
                    source=f"model.layers.{layer_idx}.self_attn.v_proj",
                    targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]
                ),
                extra_config={'group_method': 'max'}
            ))
            
            # Up-Down
            adapter_config.append(AdapterConfig(
                subgraph_type="up-down",
                mapping=MappingConfig(
                    source=f"model.layers.{layer_idx}.mlp.up_proj",
                    targets=[f"model.layers.{layer_idx}.mlp.down_proj"]
                )
            ))
        
        return adapter_config

    def get_layer_wise_norm_liner_pair(self, decoder_module: nn.Module) -> Dict:
        """层内Norm-Linear对"""
        return {
            decoder_module.input_layernorm: [
                decoder_module.self_attn.q_proj,
                decoder_module.self_attn.k_proj,
                decoder_module.self_attn.v_proj,
            ],
            decoder_module.post_attention_layernorm: [
                decoder_module.mlp.gate_proj,
                decoder_module.mlp.up_proj,
            ]
        }

    def get_layer_wise_ov_pair(self, decoder_module: nn.Module) -> Dict:
        """层内OV对"""
        return {
            decoder_module.self_attn.o_proj: decoder_module.self_attn.v_proj
        }

    def get_layer_wise_up_down_pair(self, decoder_module: nn.Module) -> Dict:
        """层内Up-Down对"""
        return {
            decoder_module.mlp.up_proj: decoder_module.mlp.down_proj
        }
