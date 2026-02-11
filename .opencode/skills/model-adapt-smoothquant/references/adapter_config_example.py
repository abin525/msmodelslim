#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
SmoothQuant adapter_config 示例
展示如何实现get_adapter_config_for_subgraph方法
"""

from typing import List
from msmodelslim.core.graph.adapter_types import AdapterConfig, MappingConfig


def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
    """
    返回SmoothQuant子图适配配置列表
    
    为每一层定义4种映射关系：
    1. input_layernorm -> QKV投影 (norm-linear)
    2. post_attention_layernorm -> MLP投影 (norm-linear)
    3. v_proj -> o_proj (ov)
    4. up_proj -> down_proj (up-down)
    """
    adapter_config = []
    
    for layer_idx in range(self.config.num_hidden_layers):
        # 1. Norm-Linear映射1: input_layernorm -> QKV投影
        norm_linear_config1 = AdapterConfig(
            subgraph_type="norm-linear",
            mapping=MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj",
                ]
            )
        )
        
        # 2. Norm-Linear映射2: post_attention_layernorm -> MLP投影
        norm_linear_config2 = AdapterConfig(
            subgraph_type="norm-linear",
            mapping=MappingConfig(
                source=f"model.layers.{layer_idx}.post_attention_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.mlp.gate_proj",
                    f"model.layers.{layer_idx}.mlp.up_proj",
                ]
            )
        )
        
        # 3. OV映射: v_proj -> o_proj
        ov_config = AdapterConfig(
            subgraph_type="ov",
            mapping=MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.v_proj",
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]
            ),
            extra_config={'group_method': 'max'}
        )
        
        # 4. Up-Down映射: up_proj -> down_proj
        up_down_config = AdapterConfig(
            subgraph_type="up-down",
            mapping=MappingConfig(
                source=f"model.layers.{layer_idx}.mlp.up_proj",
                targets=[f"model.layers.{layer_idx}.mlp.down_proj"]
            )
        )
        
        adapter_config.extend([
            norm_linear_config1,
            norm_linear_config2,
            ov_config,
            up_down_config,
        ])
    
    return adapter_config
