#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
多模态理解模型（VLM）适配器模板（Layer-wise）。

设计目标（参考 Qwen3.5 VLM 适配器）：
1. 视觉编码器整体处理（不逐层拆分）。
2. 文本解码层按需逐层加载（降低峰值内存）。
3. generate_model_visit / generate_model_forward 顺序严格一致。

注意：本模板用于“多模态理解模型”（图文问答、视觉问答），
不适用于图像/视频/语音生成模型（Diffusers/UNet/VAE 等架构）。
"""

import os
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Generator, List, Tuple
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoProcessor

from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.model.interface_hub import ModelSlimPipelineInterfaceV1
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
class MyVLMModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
):
    """VLM 基础模板：视觉整体 + 文本逐层加载。"""

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._processor = None
        super().__init__(model_type, model_path, trust_remote_code)

    # ==================== ModelInfoInterface ====================
    def get_model_pedigree(self) -> str:
        return "my_vlm"

    def get_model_type(self) -> str:
        return self.model_type

    # ==================== ModelSlimPipelineInterfaceV1 ====================
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """
        将图文样本转换为校准输入。
        样本建议格式：item.text + item.image（或 dict: {"text": ..., "image": ...}）。
        """
        self._processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            local_files_only=True,
        )
        processed = []
        for item in dataset:
            text = item.text if hasattr(item, "text") else item.get("text")
            image = item.image if hasattr(item, "image") else item.get("image")
            if text is None or image is None:
                raise InvalidModelError(
                    "VLM 校准样本需要同时包含 text 和 image。",
                    action="请提供 image+text 数据，避免纯文本样本。",
                )

            image = get_valid_read_path(str(image))
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image)},
                    {"type": "text", "text": str(text)},
                ],
            }]
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            processed.append(
                self._collect_inputs_to_device(
                    inputs,
                    device,
                    keys=[
                        "input_ids",
                        "attention_mask",
                        "position_ids",
                        "pixel_values",
                        "pixel_values_videos",
                        "image_grid_thw",
                        "video_grid_thw",
                        "cache_position",
                    ],
                    defaults={},
                )
            )
        return processed

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        逐层加载初始化：
        1) 文本层数临时改为 1
        2) 加载“视觉编码器 + 第1层文本层”
        3) 恢复原始层数，后续层在 generate_decoder_layer 中按需加载
        """
        _ = device  # v1 runner 会控制执行设备；模板默认先在 CPU 构图
        if not hasattr(self.config, "text_config"):
            raise InvalidModelError(
                "该 VLM config 缺少 text_config。",
                action="请根据实际模型结构改写 text decoder 路径。",
            )

        origin_layers = self.config.text_config.num_hidden_layers
        self.config.text_config.num_hidden_layers = 1
        self.config.use_cache = False
        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

        # TODO: 替换为目标模型类（例如 XxxForConditionalGeneration）
        model = self._create_model_instance().eval()

        self.config.text_config.num_hidden_layers = origin_layers
        self.config.text_config._attn_implementation = "eager"

        state_dict = self._get_state_dict(model)
        model.load_state_dict(state_dict, strict=False)
        get_logger().info("VLM 初始化完成：视觉模块 + 首层文本层已加载，其余文本层按需加载。")
        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """
        访问顺序必须和 generate_model_forward 一致：
        1. model.visual
        2. model.language_model.layers.{i}
        """
        yield ProcessRequest(name="model.visual", module=model.model.visual, args=(), kwargs={})
        yield from generated_decoder_layer_visit_func(
            model,
            transformer_blocks=self.generate_decoder_layer(model),
        )

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """
        建议流程：
        1. 先 yield 视觉模块，得到 image_embeds；
        2. 构造文本 inputs_embeds，并把 image_embeds 融合到图像 token 位置；
        3. 逐层 yield 文本 decoder。

        注意：不同 VLM 的融合逻辑差异很大（token id、位置编码、mask 规则），
        请对照目标模型官方 modeling 文件补全该函数。
        """
        raise NotImplementedError(
            "请参考目标 VLM 的 modeling forward，补全视觉-文本融合与逐层 forward 逻辑。"
        )

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        model.config.use_cache = need_kv_cache

    # ==================== Layer-wise Helpers ====================
    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        num_layers = self.config.text_config.num_hidden_layers
        for idx in range(num_layers):
            name = f"model.language_model.layers.{idx}"
            layer = self._load_decoder_if_not_exist(model, name, idx)
            yield name, layer

    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data["weight_map"]

    def _get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
        weight_map = self._get_weight_map()
        groups = defaultdict(list)
        for name, _ in module.named_parameters():
            full_name = f"{prefix}.{name}" if prefix else name
            if full_name in weight_map:
                groups[weight_map[full_name]].append(name)

        state_dict = {}
        for file_name, names in tqdm(groups.items(), desc=f"Loading {prefix}", leave=False):
            file_path = os.path.join(self.model_path, file_name)
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for name in names:
                    full_name = f"{prefix}.{name}" if prefix else name
                    state_dict[name] = f.get_tensor(full_name)
        return state_dict

    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None), default_dtype(torch.bfloat16):
            try:
                decoder = model.get_submodule(name)
                probe = next(decoder.parameters(), None)
                if probe is not None and probe.device.type != "meta":
                    return self._post_process_loaded_decoder(decoder)
            except (AttributeError, RuntimeError):
                pass

            module_list: nn.ModuleList = model.model.language_model.layers
            template_module = module_list[0]
            # TODO: 某些模型构造器参数不同（例如不需要 layer_idx），需按实际模型调整
            decoder = template_module.__class__(config=self.config.text_config, layer_idx=idx)
            decoder.load_state_dict(self._get_state_dict(decoder, prefix=name))
            decoder.eval()
            decoder = self._post_process_loaded_decoder(decoder)

            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder
            return decoder

    def _post_process_loaded_decoder(self, decoder: nn.Module) -> nn.Module:
        """
        可选 hook（参考 qwen3.5）：
        - MoE packed->unpacked 后进行模块替换
        - 其他层级结构兼容修正
        """
        return decoder

    def _create_model_instance(self) -> nn.Module:
        """
        创建目标 VLM 模型实例（只加载 1 层文本层）。
        需要按具体模型替换为 XxxForConditionalGeneration.from_pretrained(...).
        """
        raise NotImplementedError("请在此处实例化你的 VLM 模型类（建议 device_map='cpu'）。")
