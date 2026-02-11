#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
高级LLM模型适配器示例
展示如何为LLM创建支持多种量化算法的完整适配器

此示例适配器支持：
- W8A8动态量化
- SmoothQuant离群值抑制
- KV Cache平滑量化
- QuaRot旋转量化
- FlatQuant结构化量化
"""

from typing import List, Any, Generator, Dict
from torch import nn
from transformers import PreTrainedTokenizerBase

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph.adapter_types import AdapterConfig, MappingConfig
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func, transformers_generated_forward_func
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.interface_hub import (
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV0,
    ModelSlimPipelineInterfaceV1,
    AnalyzePipelineInterface,
    KVSmoothFusedInterface,
    SmoothQuantInterface,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    QuaRotInterface,
    LAOSOnlineRotationInterface,
)
from msmodelslim.processor.kv_smooth import KVSmoothFusedType, KVSmoothFusedUnit
from msmodelslim.processor.flat_quant import FlatQuantInterface
from msmodelslim.processor.flat_quant.flat_quant_utils.structure_pair import (
    AttnNormLinearPair,
    AttnLinearLinearPair,
    MLPNormLinearPair,
    MLPLinearLinearPair,
)
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security.model import SafeGenerator


@logger_setter()
class AdvancedLLMAdapter(TransformersModel,
                         ModelInfoInterface,
                         ModelSlimPipelineInterfaceV0,
                         ModelSlimPipelineInterfaceV1,
                         AnalyzePipelineInterface,
                         KVSmoothFusedInterface,
                         SmoothQuantInterface,
                         IterSmoothInterface,
                         FlexSmoothQuantInterface,
                         QuaRotInterface,
                         LAOSOnlineRotationInterface,
                         FlatQuantInterface,
                         ):
    """
    高级LLM模型适配器示例
    
    支持的算法：
    1. W8A8动态量化（基础）
    2. SmoothQuant - 离群值抑制
    3. KV Smooth - KV Cache量化平滑
    4. QuaRot - 基于旋转的量化
    5. FlatQuant - 结构化量化
    """

    # ==================== ModelInfoInterface 实现 ====================

    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return 'advanced_llm'

    def get_head_dim(self) -> int:
        """获取注意力头维度"""
        if hasattr(self.config, 'head_dim'):
            return self.config.head_dim
        
        get_logger().warning('config中未找到head_dim，使用hidden_size // num_attention_heads计算')
        if not hasattr(self.config, 'hidden_size'):
            raise InvalidModelError("config缺少hidden_size", action="检查config.json")
        if not hasattr(self.config, 'num_attention_heads'):
            raise InvalidModelError("config缺少num_attention_heads", action="检查config.json")
        if self.config.num_attention_heads == 0:
            raise InvalidModelError("num_attention_heads不能为0", action="检查config.json")
        
        return self.config.hidden_size // self.config.num_attention_heads

    def get_num_key_value_groups(self) -> int:
        """获取KV头分组数"""
        return self.config.num_attention_heads // self.config.num_key_value_heads

    def get_num_key_value_heads(self) -> int:
        """获取KV头数量"""
        return self.config.num_key_value_heads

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

    # ==================== Pipeline接口实现 ====================

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def handle_dataset_by_batch(self, dataset: Any, batch_size: int, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_batch_tokenized_data(calib_list=dataset, batch_size=batch_size, device=device)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        return self._load_model(device)

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(model)

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)

    # ==================== KVSmoothFusedInterface 实现 ====================

    def get_kvcache_smooth_fused_subgraph(self) -> List[KVSmoothFusedUnit]:
        """
        KV Cache平滑子图配置
        
        根据模型架构选择合适的fused_type：
        - StateViaRopeToNorm: 经过RoPE后通过Norm
        - StateViaRopeToLinear: 经过RoPE后通过Linear
        - StateViaLinear: 直接通过Linear
        """
        return [
            KVSmoothFusedUnit(
                attention_name=f"model.layers.{i}.self_attn",
                layer_idx=i,
                fused_from_query_states_name="q_proj",
                fused_from_key_states_name="k_proj",
                fused_type=KVSmoothFusedType.StateViaRopeToLinear
            )
            for i in range(self.config.num_hidden_layers)
        ]

    # ==================== SmoothQuantInterface 实现 ====================

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """
        SmoothQuant子图适配配置
        
        定义Norm-Linear、OV、Up-Down三种映射关系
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

    def get_layer_wise_norm_liner_pair(self, decoder_module: nn.Module):
        """层内Norm-Linear对（用于层内SmoothQuant）"""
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

    def get_layer_wise_ov_pair(self, decoder_module: nn.Module):
        """层内OV对"""
        return {decoder_module.self_attn.o_proj: decoder_module.self_attn.v_proj}

    def get_layer_wise_up_down_pair(self, decoder_module: nn.Module):
        """层内Up-Down对"""
        return {decoder_module.mlp.up_proj: decoder_module.mlp.down_proj}

    # ==================== QuaRotInterface 实现 ====================

    def get_ln_fuse_map(self):
        """
        LayerNorm融合映射
        返回: (layernorm_map, extra_ln_linear_map)
        """
        ln_linear_map = {}
        
        for layer_idx in range(self.config.num_hidden_layers):
            # 注意力层的LayerNorm融合
            ln_linear_map[f"model.layers.{layer_idx}.input_layernorm"] = [
                f"model.layers.{layer_idx}.self_attn.q_proj",
                f"model.layers.{layer_idx}.self_attn.k_proj",
                f"model.layers.{layer_idx}.self_attn.v_proj",
            ]
            
            # MLP层的LayerNorm融合
            ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] = [
                f"model.layers.{layer_idx}.mlp.gate_proj",
                f"model.layers.{layer_idx}.mlp.up_proj",
            ]
        
        # 最后的Norm融合到lm_head
        ln_linear_map["model.norm"] = ['lm_head']
        
        return {}, ln_linear_map

    def get_bake_names(self):
        """需要烘焙的权重名称"""
        return [], []

    def get_rotate_map(self, block_size):
        """
        旋转映射配置
        
        Args:
            block_size: 旋转块大小
            
        Returns:
            (pre_run_rotations, rotation_pairs)
        """
        # 创建旋转命令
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
        
        # 预运行旋转（embedding）
        pre_run_left = {}
        pre_run_right = {f"model.embed_tokens": rot}
        pre_run = QuaRotInterface.RotatePair(left_rot=pre_run_left, right_rot=pre_run_right)
        
        # 主旋转
        left_rot = {}
        right_rot = {f"lm_head": rot}
        
        for layer_idx in range(self.config.num_hidden_layers):
            # 注意力层
            right_rot[f"model.layers.{layer_idx}.self_attn.q_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.self_attn.k_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot
            
            # MLP层
            right_rot[f"model.layers.{layer_idx}.mlp.gate_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.up_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.mlp.down_proj"] = rot
        
        rot_pairs = {
            'rot': QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)
        }
        
        # UV旋转（V->O的特殊处理）
        left_rot_uv = {}
        right_rot_uv = {}
        for layer_idx in range(self.config.num_hidden_layers):
            left_rot_uv[f"model.layers.{layer_idx}.self_attn.v_proj"] = rot_uv
            right_rot_uv[f"model.layers.{layer_idx}.self_attn.o_proj"] = rot_uv
        rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(left_rot=left_rot_uv, right_rot=right_rot_uv)
        
        return [pre_run], [pair for pair in rot_pairs.values()]

    # ==================== FlatQuantInterface 实现 ====================

    def get_flatquant_subgraph(self) -> List[Dict[str, object]]:
        """
        FlatQuant子图配置
        
        定义结构对用于结构化量化
        """
        head_dim = self.get_head_dim()
        num_attention_heads = self.config.num_attention_heads
        
        structure_configs = []
        
        for layer_idx in range(self.config.num_hidden_layers):
            # 1. 注意力Norm-Linear对
            structure_configs.append({
                "source": f"model.layers.{layer_idx}.input_layernorm",
                "targets": [
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj",
                ],
                "pair_class": AttnNormLinearPair
            })
            
            # 2. 注意力Linear-Linear对（V->O）
            structure_configs.append({
                "source": f"model.layers.{layer_idx}.self_attn.v_proj",
                "targets": [f"model.layers.{layer_idx}.self_attn.o_proj"],
                "pair_class": AttnLinearLinearPair,
                "extra_config": {
                    'head_dim': head_dim,
                    'num_attention_heads': num_attention_heads
                }
            })
            
            # 3. MLP Norm-Linear对
            structure_configs.append({
                "source": f"model.layers.{layer_idx}.post_attention_layernorm",
                "targets": [
                    f"model.layers.{layer_idx}.mlp.gate_proj",
                    f"model.layers.{layer_idx}.mlp.up_proj",
                ],
                "pair_class": MLPNormLinearPair
            })
            
            # 4. MLP Linear-Linear对（Up->Down）
            structure_configs.append({
                "source": f"model.layers.{layer_idx}.mlp.up_proj",
                "targets": [f"model.layers.{layer_idx}.mlp.down_proj"],
                "pair_class": MLPLinearLinearPair
            })
        
        return structure_configs

    # ==================== 自定义分词器 ====================

    def _load_tokenizer(self, trust_remote_code=False) -> PreTrainedTokenizerBase:
        """
        加载分词器
        可根据模型需要自定义special tokens
        """
        return SafeGenerator.get_tokenizer_from_pretrained(
            model_path=str(self.model_path),
            use_fast=False,
            legacy=False,
            trust_remote_code=trust_remote_code
        )
