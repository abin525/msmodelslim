#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
基础模型适配器示例 - Qwen2.5
展示如何实现仅支持基础W8A8量化的适配器
"""

from typing import List, Any, Generator
from torch import nn
from transformers import PreTrainedTokenizerBase
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    transformers_generated_forward_func
)
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.interface_hub import (
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV0,
    ModelSlimPipelineInterfaceV1,
    AnalyzePipelineInterface
)
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import logger_setter
from msmodelslim.utils.security.model import SafeGenerator


@logger_setter()
class Qwen25ModelAdapter(TransformersModel,
                         ModelInfoInterface,
                         ModelSlimPipelineInterfaceV0,
                         ModelSlimPipelineInterfaceV1,
                         AnalyzePipelineInterface):

    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return "qwen2_5"

    def get_head_dim(self) -> int:
        if not hasattr(self.config, "hidden_size"):
            raise InvalidModelError("config缺少hidden_size")
        if not hasattr(self.config, "num_attention_heads"):
            raise InvalidModelError("config缺少num_attention_heads")
        return self.config.hidden_size // self.config.num_attention_heads

    def get_num_key_value_groups(self) -> int:
        return self.config.num_attention_heads // self.config.num_key_value_heads

    def get_num_key_value_heads(self) -> int:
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

    def load_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        return self._load_model(device)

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

    def _load_tokenizer(self, trust_remote_code=False) -> PreTrainedTokenizerBase:
        return SafeGenerator.get_tokenizer_from_pretrained(
            model_path=str(self.model_path),
            use_fast=False,
            legacy=False,
            padding_side="left",
            pad_token="<|extra_0|>",
            eos_token="<|endoftext|>",
            trust_remote_code=trust_remote_code
        )
