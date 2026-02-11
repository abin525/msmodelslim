#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
QuaRot 完整适配器扩展示例
在基础适配器上添加QuaRot支持
"""

from typing import List, Any, Generator, Dict, Tuple
from torch import nn
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    transformers_generated_forward_func
)
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.interface_hub import (
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    QuaRotInterface,
    LAOSOnlineRotationInterface,
)
from msmodelslim.utils.logging import logger_setter


@logger_setter()
class MyModelWithQuaRotAdapter(TransformersModel,
                               ModelInfoInterface,
                               ModelSlimPipelineInterfaceV1,
                               QuaRotInterface,
                               LAOSOnlineRotationInterface):
    """
    支持QuaRot的模型适配器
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

    # ========== QuaRotInterface ==========
    
    def get_ln_fuse_map(self) -> Tuple[Dict, Dict]:
        """LayerNorm融合映射"""
        ln_linear_map: Dict[str, List[str]] = {}
        
        for layer_idx in range(self.config.num_hidden_layers):
            # 注意力层
            ln_linear_map[f"model.layers.{layer_idx}.input_layernorm"] = [
                f"model.layers.{layer_idx}.self_attn.q_proj",
                f"model.layers.{layer_idx}.self_attn.k_proj",
                f"model.layers.{layer_idx}.self_attn.v_proj",
            ]
            # MLP层
            ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] = [
                f"model.layers.{layer_idx}.mlp.gate_proj",
                f"model.layers.{layer_idx}.mlp.up_proj",
            ]
        
        # 最终Norm
        ln_linear_map["model.norm"] = ["lm_head"]
        
        return {}, ln_linear_map

    def get_bake_names(self) -> Tuple[List, List]:
        """烘焙权重名称"""
        return [], []

    def get_rotate_map(self, block_size: int) -> Tuple[List, List]:
        """旋转映射配置"""
        rot = QuaRotInterface.get_rotate_command(
            size=self.config.hidden_size,
            block_size=block_size,
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
        )
        
        rot_uv = QuaRotInterface.get_rotate_command(
            size=self.get_head_dim(),
            block_size=block_size,
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
        )
        
        # 预运行旋转
        pre_run_left: Dict[str, any] = {}
        pre_run_right: Dict[str, any] = {"model.embed_tokens": rot}
        pre_run = QuaRotInterface.RotatePair(
            left_rot=pre_run_left,
            right_rot=pre_run_right
        )
        
        # 主旋转
        left_rot: Dict[str, any] = {}
        right_rot: Dict[str, any] = {"lm_head": rot}
        
        for layer_idx in range(self.config.num_hidden_layers):
            right_rot[f"model.layers.{layer_idx}.self_attn.q_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.self_attn.k_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot
            
            right_rot[f"model.layers.{layer_idx}.mlp.gate_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.up_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.mlp.down_proj"] = rot
        
        rot_pairs = {
            'rot': QuaRotInterface.RotatePair(
                left_rot=left_rot,
                right_rot=right_rot
            )
        }
        
        # UV旋转
        left_rot_uv: Dict[str, any] = {}
        right_rot_uv: Dict[str, any] = {}
        
        for layer_idx in range(self.config.num_hidden_layers):
            left_rot_uv[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot_uv
            right_rot_uv[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot_uv
        
        rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(
            left_rot=left_rot_uv,
            right_rot=right_rot_uv
        )
        
        return [pre_run], [pair for pair in rot_pairs.values()]
