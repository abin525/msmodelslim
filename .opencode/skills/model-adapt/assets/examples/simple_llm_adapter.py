#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
简单LLM模型适配器示例
展示如何为标准的Decoder-only LLM创建基础适配器

此示例适配器支持：
- W8A8动态量化
- W4A16权重量化
- 基础模型信息获取
"""

from typing import List, Any, Generator
from torch import nn
from transformers import PreTrainedTokenizerBase

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func, transformers_generated_forward_func
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.interface_hub import (
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV0,
    ModelSlimPipelineInterfaceV1,
    AnalyzePipelineInterface,
)
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import logger_setter
from msmodelslim.utils.security.model import SafeGenerator


@logger_setter()
class SimpleLLMAdapter(TransformersModel,
                       ModelInfoInterface,           # 提供模型基本信息
                       ModelSlimPipelineInterfaceV0, # 支持V0量化服务
                       ModelSlimPipelineInterfaceV1, # 支持V1量化服务
                       AnalyzePipelineInterface,     # 支持模型分析
                       ):
    """
    简单LLM模型适配器示例
    
    模型结构假设：
    - 标准Decoder-only架构
    - 层命名: model.layers.{layer_idx}
    - 注意力: self_attn.{q_proj,k_proj,v_proj,o_proj}
    - MLP: mlp.{gate_proj,up_proj,down_proj}
    - 归一化: input_layernorm, post_attention_layernorm
    """

    # ==================== ModelInfoInterface 实现 ====================

    def get_model_type(self) -> str:
        """返回模型类型标识"""
        return self.model_type

    def get_model_pedigree(self) -> str:
        """返回模型家族类型"""
        return 'simple_llm'

    def get_head_dim(self) -> int:
        """返回注意力头的维度"""
        if hasattr(self.config, 'head_dim'):
            return self.config.head_dim
        # 如果config中没有head_dim，计算得出
        if not hasattr(self.config, 'hidden_size') or not hasattr(self.config, 'num_attention_heads'):
            raise InvalidModelError("config缺少必要的字段", action="请检查config.json")
        return self.config.hidden_size // self.config.num_attention_heads

    def get_num_key_value_groups(self) -> int:
        """返回KV头的分组数（用于GQA）"""
        return self.config.num_attention_heads // self.config.num_key_value_heads

    def get_num_key_value_heads(self) -> int:
        """返回KV头的数量"""
        return self.config.num_key_value_heads

    def get_hidden_dim(self) -> int:
        """返回隐藏层维度"""
        return self.config.hidden_size

    def get_num_attention_heads(self) -> int:
        """返回注意力头数量"""
        return self.config.num_attention_heads

    def get_lm_head(self) -> str:
        """返回语言模型头的模块名称"""
        return "lm_head"

    def get_pre_head_layernorm(self) -> str:
        """返回head前的归一化层名称"""
        return "model.norm"

    def get_embedding(self) -> str:
        """返回词嵌入层名称"""
        return "model.embed_tokens"

    # ==================== ModelSlimPipelineInterfaceV0 实现 ====================

    def load_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """加载模型（V0接口）"""
        return self._load_model(device)

    # ==================== ModelSlimPipelineInterfaceV1 实现 ====================

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """
        处理校准数据
        将文本列表转换为tokenized输入
        """
        return self._get_tokenized_data(dataset, device)

    def handle_dataset_by_batch(self,
                                dataset: Any,
                                batch_size: int,
                                device: DeviceType = DeviceType.NPU) -> List[Any]:
        """批处理校准数据"""
        return self._get_batch_tokenized_data(
            calib_list=dataset,
            batch_size=batch_size,
            device=device
        )

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """初始化模型（V1接口）"""
        return self._load_model(device)

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """
        模型分段访问
        按DecoderLayer分段，用于逐层量化
        """
        yield from generated_decoder_layer_visit_func(model)

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """
        模型前向分段
        与generate_model_visit对应，用于逐层校准
        """
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """启用/禁用KV Cache"""
        return self._enable_kv_cache(model, need_kv_cache)

    # ==================== 可选：自定义分词器 ====================

    def _load_tokenizer(self, trust_remote_code=False) -> PreTrainedTokenizerBase:
        """
        自定义分词器加载
        如果模型需要特殊的分词器配置，重写此方法
        """
        return SafeGenerator.get_tokenizer_from_pretrained(
            model_path=str(self.model_path),
            use_fast=False,
            legacy=False,
            trust_remote_code=trust_remote_code
        )
