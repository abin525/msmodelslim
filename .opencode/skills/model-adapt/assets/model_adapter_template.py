#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
基础模型适配器模板（LLM，含逐层加载示例）
适用于 HuggingFace Transformers 的 Decoder-only LLM。

设计目标（参考 qwen3.5 逐层加载思路）：
1. 初始化时仅加载首层（降低峰值内存）。
2. 后续 decoder 层按需懒加载。
3. generate_model_visit / generate_model_forward 顺序保持一致。

如果是多模态理解模型（VLM），请使用：
assets/vlm_model_adapter_template.py
"""

import os
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from typing import List, Any, Generator, Dict, Tuple
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    transformers_generated_forward_func
)
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.interface_hub import (
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1
)
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import get_valid_read_path, json_safe_load


@contextmanager
def default_dtype(dtype: torch.dtype):
    original = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(original)


@logger_setter()
class MyModelAdapter(TransformersModel,
                     ModelInfoInterface,
                     ModelSlimPipelineInterfaceV1):

    # ==================== ModelInfoInterface ====================
    def get_model_pedigree(self) -> str:
        return "my_model"

    def get_model_type(self) -> str:
        return self.model_type

    # ==================== ModelSlimPipelineInterfaceV1 ====================
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        逐层加载初始化（LLM）：
        1) 临时将层数改为 1
        2) 初始化模型骨架 + 首层
        3) 恢复原始层数，其余层在 generate_decoder_layer 按需加载
        """
        _ = device
        if not hasattr(self.config, "num_hidden_layers"):
            raise InvalidModelError(
                "该 LLM config 缺少 num_hidden_layers。",
                action="请按目标模型实际 config 字段改写 init_model。",
            )

        origin_layers = self.config.num_hidden_layers
        self.config.num_hidden_layers = 1
        self.config.use_cache = False
        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

        model = self._create_model_instance().eval()

        self.config.num_hidden_layers = origin_layers
        state_dict = self._get_state_dict(model)
        model.load_state_dict(state_dict, strict=False)
        get_logger().info("LLM 初始化完成：首层已加载，其余层按需加载。")
        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(
            model,
            transformer_blocks=self.generate_decoder_layer(model),
        )

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)

    # ==================== Layer-wise Helpers ====================
    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        num_layers = self.config.num_hidden_layers
        for idx in range(num_layers):
            name = f"{self._decoder_layer_prefix()}.{idx}"
            layer = self._load_decoder_if_not_exist(model, name, idx)
            yield name, layer

    def _decoder_layer_prefix(self) -> str:
        """
        按模型结构返回 decoder 层前缀。
        常见值：
        - model.layers
        - model.decoder.layers
        - model.language_model.layers
        """
        return "model.layers"

    def _get_decoder_module_list(self, model: nn.Module) -> nn.ModuleList:
        path = self._decoder_layer_prefix()
        module_list = model.get_submodule(path)
        if not isinstance(module_list, nn.ModuleList):
            raise InvalidModelError(
                f"decoder 路径不是 ModuleList: {path}",
                action="请检查 _decoder_layer_prefix() 返回值是否正确。",
            )
        return module_list

    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data["weight_map"]

    def _get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
        weight_map = self._get_weight_map()
        file_groups = defaultdict(list)
        for param_name, _ in module.named_parameters():
            full_name = f"{prefix}.{param_name}" if prefix else param_name
            if full_name in weight_map:
                file_groups[weight_map[full_name]].append(param_name)

        state_dict = {}
        for file_name, names in tqdm(file_groups.items(), desc=f"Loading {prefix}", leave=False):
            file_path = os.path.join(self.model_path, file_name)
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for param_name in names:
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    state_dict[param_name] = f.get_tensor(full_name)
        return state_dict

    def _is_layer_loaded(self, layer: nn.Module) -> bool:
        probe = next(layer.parameters(), None)
        return probe is not None and probe.device.type != "meta"

    def _post_process_loaded_decoder(self, layer: nn.Module) -> nn.Module:
        """
        可选 hook：用于 MoE unpack 后模块替换等后处理。
        默认直接返回，目标模型可重写。
        """
        return layer

    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None), default_dtype(torch.bfloat16):
            try:
                decoder = model.get_submodule(name)
                if self._is_layer_loaded(decoder):
                    return self._post_process_loaded_decoder(decoder)
            except (AttributeError, RuntimeError):
                pass

            get_logger().info(f"Loading decoder layer {idx}: {name}")
            module_list = self._get_decoder_module_list(model)
            template_module = module_list[0]
            decoder = template_module.__class__(config=self.config, layer_idx=idx)

            state_dict = self._get_state_dict(decoder, prefix=name)
            decoder.load_state_dict(state_dict, strict=False)
            decoder.eval()
            decoder = self._post_process_loaded_decoder(decoder)

            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder
            return decoder

    def _create_model_instance(self) -> nn.Module:
        """
        创建目标 LLM 实例（建议 from_pretrained + device_map='cpu'）。
        需按具体模型替换。
        """
        raise NotImplementedError("请在此处实例化你的 LLM 模型类。")
