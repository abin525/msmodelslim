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

import os
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Tuple, Type
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoProcessor
from transformers.masking_utils import create_causal_mask

from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.model.interface_hub import (
    FlexSmoothQuantInterface,
    IterSmoothInterface,
    ModelSlimPipelineInterfaceV1,
)
from msmodelslim.processor.quarot import QuaRotInterface
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import get_valid_read_path, json_safe_load, MAX_READ_FILE_SIZE_32G

VLM_CALIB_INPUT_KEYS = [
    "input_ids",
    "attention_mask",
    "position_ids",
    "past_key_values",
    "inputs_embeds",
    "labels",
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "cache_position",
    "logits_to_keep",
]
VLM_CALIB_INPUT_DEFAULTS = {"logits_to_keep": 0}


@dataclass
class TextDecoderForwardContext:
    inputs_embeds: torch.Tensor
    visual_pos_masks: torch.Tensor
    cache_position: torch.Tensor
    attention_mask: Any
    text_position_ids: torch.Tensor
    position_embeddings: Any


def get_calib_image_and_text(item) -> Tuple[Optional[str], Optional[str]]:
    if isinstance(item, VlmCalibSample):
        return item.image, item.text
    return item.get("image"), item.get("text")


def validate_image_text_calib_dataset(dataset: Iterable, model_label: str) -> None:
    for item in dataset:
        image_path, text = get_calib_image_and_text(item)
        if image_path is None or text is None:
            raise UnsupportedError(
                (f"{model_label} adapter currently requires both image and text for calibration."),
                action=(
                    "Please use multimodal (image+text) calibration data; pure-text or "
                    "missing image is not supported yet."
                ),
            )


def build_image_text_messages(image_path: str, text: str) -> List[dict]:
    content = [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": text},
    ]
    return [{"role": "user", "content": content}]


def merge_image_embeds_into_inputs(
    model: nn.Module,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    image_embeds,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(image_embeds, (list, tuple)):
        image_embeds_cat = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
    else:
        image_embeds_cat = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)

    image_mask = (input_ids == model.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds_cat)
    visual_pos_masks = image_mask[..., 0]
    return inputs_embeds, visual_pos_masks


def prepare_text_decoder_forward_context(
    model: nn.Module,
    input_ids: torch.Tensor,
    image_grid_thw: torch.Tensor,
    attention_mask: torch.Tensor,
    inputs_embeds: torch.Tensor,
    visual_pos_masks: torch.Tensor,
) -> TextDecoderForwardContext:
    cache_position = torch.arange(0, inputs_embeds.shape[1], device=inputs_embeds.device)

    position_ids, _rope_deltas = model.model.get_rope_index(
        input_ids=input_ids,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
    )

    if position_ids.ndim == 2:
        position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

    text_position_ids = position_ids[0]
    attention_mask = create_causal_mask(
        config=model.config.text_config,
        input_embeds=inputs_embeds,
        attention_mask=attention_mask,
        cache_position=cache_position,
        past_key_values=None,
        position_ids=text_position_ids,
    )
    position_embeddings = model.model.language_model.rotary_emb(inputs_embeds, position_ids)

    return TextDecoderForwardContext(
        inputs_embeds=inputs_embeds,
        visual_pos_masks=visual_pos_masks,
        cache_position=cache_position,
        attention_mask=attention_mask,
        text_position_ids=text_position_ids,
        position_embeddings=position_embeddings,
    )


def build_decoder_layer_forward_kwargs(ctx: TextDecoderForwardContext) -> Dict[str, Any]:
    return {
        "attention_mask": ctx.attention_mask,
        "position_ids": ctx.text_position_ids,
        "cache_position": ctx.cache_position,
        "position_embeddings": ctx.position_embeddings,
        "past_key_values": None,
        "use_cache": False,
    }


def inject_deepstack_features(
    hidden_states: torch.Tensor,
    layer_idx: int,
    deepstack_image_embeds: Optional[List[torch.Tensor]],
    visual_pos_masks: torch.Tensor,
) -> torch.Tensor:
    if deepstack_image_embeds is not None and layer_idx < len(deepstack_image_embeds):
        visual_embeds = deepstack_image_embeds[layer_idx].to(hidden_states.device, hidden_states.dtype)
        hidden_states = hidden_states.clone()
        hidden_states[visual_pos_masks, :] = hidden_states[visual_pos_masks, :] + visual_embeds
    return hidden_states


def iter_text_decoder_layer_forwards(
    model: nn.Module,
    ctx: TextDecoderForwardContext,
    decoder_layers: Iterable[Tuple[str, nn.Module]],
    deepstack_image_embeds: Optional[List[torch.Tensor]],
) -> Generator[ProcessRequest, Any, None]:
    hidden_states = ctx.inputs_embeds
    layer_kwargs = build_decoder_layer_forward_kwargs(ctx)

    for layer_idx, (name, layer) in enumerate(decoder_layers):
        hidden_states = yield ProcessRequest(
            name=name,
            module=layer,
            args=(hidden_states,),
            kwargs=layer_kwargs,
        )
        hidden_states = inject_deepstack_features(
            hidden_states, layer_idx, deepstack_image_embeds, ctx.visual_pos_masks
        )


def load_module_state_dict_from_safetensors(
    model_path: Path,
    weight_map: Dict[str, str],
    module: nn.Module,
    prefix: str = "",
) -> Dict[str, torch.Tensor]:
    param_names = [name for name, _ in module.named_parameters()]

    file_groups = defaultdict(list)
    for param_name in param_names:
        full_name = f"{prefix}.{param_name}" if prefix else param_name
        if full_name in weight_map:
            file_name = weight_map[full_name]
            file_groups[file_name].append(param_name)

    state_dict = {}
    for file_name, names in tqdm(file_groups.items(), desc=f"Loading {prefix}", leave=False):
        file_path = os.path.join(model_path, file_name)
        file_path = get_valid_read_path(file_path, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G)

        with safe_open(file_path, framework="pt", device="cpu") as f:
            for param_name in names:
                full_name = f"{prefix}.{param_name}" if prefix else param_name
                state_dict[param_name] = f.get_tensor(full_name)

    return state_dict


def try_get_loaded_decoder_layer(model: nn.Module, name: str, idx: int) -> Optional[nn.Module]:
    try:
        decoder = model.get_submodule(name)
        try:
            _ = decoder.input_layernorm.weight.device
            get_logger().debug("Layer %d already loaded", idx)
            return decoder
        except RuntimeError:
            return None
    except AttributeError:
        return None


def append_decoder_to_language_model(model: nn.Module, decoder: nn.Module, idx: int) -> None:
    module_list: nn.ModuleList = model.model.language_model.layers
    if len(module_list) <= idx:
        module_list.append(decoder)
    else:
        module_list[idx] = decoder


def set_model_use_cache(model: nn.Module, need_kv_cache: bool) -> None:
    model.config.use_cache = need_kv_cache
    get_logger().info("KV cache %s", "enabled" if need_kv_cache else "disabled")


def build_language_model_input_layernorm_mapping(layer_idx: int) -> MappingConfig:
    layer = f"model.language_model.layers.{layer_idx}"
    return MappingConfig(
        source=f"{layer}.input_layernorm",
        targets=[
            f"{layer}.self_attn.q_proj",
            f"{layer}.self_attn.k_proj",
            f"{layer}.self_attn.v_proj",
        ],
    )


def build_language_model_ov_mapping(layer_idx: int) -> MappingConfig:
    layer = f"model.language_model.layers.{layer_idx}"
    return MappingConfig(
        source=f"{layer}.self_attn.v_proj",
        targets=[f"{layer}.self_attn.o_proj"],
    )


def build_language_model_input_ln_fuse_map(config) -> Dict[str, List[str]]:
    ln_linear_map = {}
    for layer_idx in range(config.num_hidden_layers):
        layer = f"model.language_model.layers.{layer_idx}"
        ln_linear_map[f"{layer}.input_layernorm"] = [
            f"{layer}.self_attn.q_proj",
            f"{layer}.self_attn.k_proj",
            f"{layer}.self_attn.v_proj",
        ]
    return ln_linear_map


def build_qwen3_vl_dense_ln_fuse_map(config) -> Dict[str, List[str]]:
    ln_linear_map = build_language_model_input_ln_fuse_map(config)
    for layer_idx in range(config.num_hidden_layers):
        layer = f"model.language_model.layers.{layer_idx}"
        ln_linear_map[f"{layer}.post_attention_layernorm"] = [
            f"{layer}.mlp.{proj}" for proj in ["gate_proj", "up_proj"]
        ]
    ln_linear_map["model.language_model.norm"] = ["lm_head"]
    return ln_linear_map


def build_qwen3_vl_moe_ln_fuse_map(config) -> Dict[str, List[str]]:
    ln_linear_map = build_language_model_input_ln_fuse_map(config)
    for layer_idx in range(config.num_hidden_layers):
        layer = f"model.language_model.layers.{layer_idx}"
        ln_linear_map[f"{layer}.post_attention_layernorm"] = [
            f"{layer}.mlp.experts.{i}.{proj}" for proj in ["gate_proj", "up_proj"] for i in range(config.num_experts)
        ]
        ln_linear_map[f"{layer}.post_attention_layernorm"].append(f"{layer}.mlp.gate")
    ln_linear_map["model.language_model.norm"] = ["lm_head"]
    return ln_linear_map


def get_first_calib_sample(inputs: Any) -> Any:
    if isinstance(inputs, list):
        return inputs[0]
    return inputs


def handle_vlm_calib_dataset(adapter, dataset: Iterable, device: DeviceType, calib_model_label: str) -> List[Any]:
    adapter._processor = AutoProcessor.from_pretrained(  # nosec B615
        adapter.model_path,
        trust_remote_code=adapter.trust_remote_code,
        local_files_only=True,
    )
    validate_image_text_calib_dataset(dataset, calib_model_label)

    processed_data = []
    for item in tqdm(dataset, desc="Processing calibration dataset"):
        image_path, text = get_calib_image_and_text(item)
        image_path = get_valid_read_path(image_path)
        messages = build_image_text_messages(image_path, text)
        inputs = adapter._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        processed_item = adapter._collect_inputs_to_device(
            inputs,
            device,
            keys=VLM_CALIB_INPUT_KEYS,
            defaults=VLM_CALIB_INPUT_DEFAULTS,
        )
        processed_data.append(processed_item)

    get_logger().info("Processed %d multimodal vlm samples", len(processed_data))
    return processed_data


def begin_qwen3_vl_layerwise_init(adapter) -> int:
    origin_layers = adapter.config.text_config.num_hidden_layers
    get_logger().info(
        "Model with %d text layers + %d vision layers",
        origin_layers,
        adapter.config.vision_config.depth,
    )
    adapter.config.text_config.num_hidden_layers = 1
    adapter.config.use_cache = False
    adapter.model_path = get_valid_read_path(str(adapter.model_path), is_dir=True, check_user_stat=True)
    return origin_layers


def restore_qwen3_vl_layer_count(adapter, origin_layers: int) -> None:
    adapter.config.text_config.num_hidden_layers = origin_layers
    adapter.config.text_config._attn_implementation = "eager"


def load_qwen3_vl_initial_state_dict(
    adapter,
    model: nn.Module,
    *,
    target_dtype: Optional[torch.dtype] = None,
    strict: bool = False,
) -> None:
    get_logger().info("Loading weights for vision encoder, first decoder layer, and lm_head...")
    state_dict = adapter._get_state_dict(model)
    if target_dtype is not None:
        state_dict = {k: v.to(target_dtype) for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if missing:
        get_logger().warning(
            "load_state_dict with strict=False: missing key(s) in state_dict: %s",
            missing,
        )
    if unexpected:
        get_logger().debug("load_state_dict unexpected keys: %s", unexpected)


def finish_qwen3_vl_layerwise_model_init(
    adapter,
    model: nn.Module,
    origin_layers: int,
    *,
    target_dtype: Optional[torch.dtype] = None,
    strict: bool = False,
) -> None:
    restore_qwen3_vl_layer_count(adapter, origin_layers)
    load_qwen3_vl_initial_state_dict(adapter, model, target_dtype=target_dtype, strict=strict)
    sync_qwen3_vl_attention_head_config(model)
    get_logger().info(
        "Model initialized with %d layers (1 loaded, others will be loaded on-demand)",
        origin_layers,
    )


def build_language_model_attention_subgraph_configs(layer_idx: int) -> List[AdapterConfig]:
    return [
        AdapterConfig(
            subgraph_type="norm-linear",
            mapping=build_language_model_input_layernorm_mapping(layer_idx),
        ),
        AdapterConfig(
            subgraph_type="ov",
            mapping=build_language_model_ov_mapping(layer_idx),
            extra_config={"group_method": "max"},
        ),
    ]


def build_dense_mlp_subgraph_configs(layer: str) -> List[AdapterConfig]:
    return [
        AdapterConfig(
            subgraph_type="norm-linear",
            mapping=MappingConfig(
                source=f"{layer}.post_attention_layernorm",
                targets=[f"{layer}.mlp.gate_proj", f"{layer}.mlp.up_proj"],
            ),
        ),
        AdapterConfig(
            subgraph_type="up-down",
            mapping=MappingConfig(
                source=f"{layer}.mlp.up_proj",
                targets=[f"{layer}.mlp.down_proj"],
            ),
        ),
    ]


def build_qwen3_vl_dense_subgraph_configs(num_hidden_layers: int) -> List[AdapterConfig]:
    adapter_config: List[AdapterConfig] = []
    for layer_idx in range(num_hidden_layers):
        layer = f"model.language_model.layers.{layer_idx}"
        adapter_config.extend(build_language_model_attention_subgraph_configs(layer_idx))
        adapter_config.extend(build_dense_mlp_subgraph_configs(layer))
    return adapter_config


def build_qwen3_vl_moe_subgraph_configs(text_config) -> List[AdapterConfig]:
    adapter_config: List[AdapterConfig] = []
    for layer_idx in range(text_config.num_hidden_layers):
        adapter_config.extend(build_language_model_attention_subgraph_configs(layer_idx))
        if layer_idx not in text_config.mlp_only_layers:
            if (layer_idx + 1) % text_config.decoder_sparse_step != 0:
                layer = f"model.language_model.layers.{layer_idx}"
                adapter_config.extend(build_dense_mlp_subgraph_configs(layer))
    return adapter_config


def sync_qwen3_vl_attention_head_config(model: nn.Module) -> None:
    if hasattr(model.config.text_config, "num_attention_heads"):
        model.config.num_attention_heads = model.config.text_config.num_attention_heads
        get_logger().info("Set model.config.num_attention_heads = %d", model.config.num_attention_heads)
    if hasattr(model.config.text_config, "num_key_value_heads"):
        model.config.num_key_value_heads = model.config.text_config.num_key_value_heads
        get_logger().info("Set model.config.num_key_value_heads = %d", model.config.num_key_value_heads)


def generate_vlm_model_visit(adapter, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
    get_logger().info("Processing vision encoder...")
    yield ProcessRequest(name="model.visual", module=model.model.visual, args=(), kwargs={})
    get_logger().info("Processing text decoder layers...")
    yield from generated_decoder_layer_visit_func(model, transformer_blocks=adapter.generate_decoder_layer(model))


def generate_vlm_model_forward(
    adapter,
    model: nn.Module,
    inputs: Any,
) -> Generator[ProcessRequest, Any, None]:
    sample = get_first_calib_sample(inputs)
    pixel_values = sample["pixel_values"]
    image_grid_thw = sample["image_grid_thw"]

    image_embeds, deepstack_image_embeds = yield ProcessRequest(
        name="model.visual",
        module=model.model.visual,
        args=(pixel_values, image_grid_thw),
        kwargs={},
    )

    input_ids = sample["input_ids"]
    attention_mask = sample["attention_mask"]
    inputs_embeds = model.model.language_model.embed_tokens(input_ids)
    inputs_embeds, visual_pos_masks = merge_image_embeds_into_inputs(model, input_ids, inputs_embeds, image_embeds)
    forward_ctx = prepare_text_decoder_forward_context(
        model, input_ids, image_grid_thw, attention_mask, inputs_embeds, visual_pos_masks
    )
    yield from iter_text_decoder_layer_forwards(
        model,
        forward_ctx,
        adapter.generate_decoder_layer(model),
        deepstack_image_embeds,
    )


def load_qwen3_vl_decoder_layer(
    adapter,
    model: nn.Module,
    name: str,
    idx: int,
    decoder_layer_cls: Type[nn.Module],
    *,
    convert_dtype: bool = False,
    on_loaded: Optional[Callable[[nn.Module, int], None]] = None,
) -> nn.Module:
    decoder = try_get_loaded_decoder_layer(model, name, idx)
    if decoder is not None:
        return decoder

    get_logger().info("Loading decoder layer %d...", idx)
    with patch.object(nn.Linear, "reset_parameters", lambda _self: None):
        get_logger().info("Creating decoder layer %d structure...", idx)
        decoder = decoder_layer_cls(adapter.config.text_config, layer_idx=idx)
        state_dict = adapter._get_state_dict(decoder, prefix=name)
        if convert_dtype:
            model_dtype = getattr(adapter, "_model_torch_dtype", None) or next(model.parameters()).dtype
            state_dict = {k: v.to(model_dtype) for k, v in state_dict.items()}
        decoder.load_state_dict(state_dict)
        decoder.eval()
        append_decoder_to_language_model(model, decoder, idx)
        get_logger().info("Decoder layer %d loaded successfully", idx)

    if on_loaded is not None:
        on_loaded(decoder, idx)
    return decoder


class Qwen3VLAdapterInitMixin:
    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._processor = None
        self._tokenizer = None
        super().__init__(model_type, model_path, trust_remote_code)


class Qwen3VLSafetensorsLoaderMixin:
    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data["weight_map"]

    def _get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
        return load_module_state_dict_from_safetensors(self.model_path, self._get_weight_map(), module, prefix)


class Qwen3VLDecoderVisitMixin:
    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        num_layers = self.config.text_config.num_hidden_layers
        for layer_idx in range(num_layers):
            name = f"model.language_model.layers.{layer_idx}"
            layer = self._load_decoder_if_not_exist(model, name, layer_idx)
            yield name, layer

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        set_model_use_cache(model, need_kv_cache)


class Qwen3VLAdapterCoreMixin(Qwen3VLAdapterInitMixin, Qwen3VLSafetensorsLoaderMixin, Qwen3VLDecoderVisitMixin):
    """Shared Qwen3-VL / Qwen3-VL-MoE adapter methods."""

    MODEL_PEDIGREE: str = ""
    CALIB_MODEL_LABEL: str = ""

    def get_model_pedigree(self) -> str:
        return self.MODEL_PEDIGREE

    def get_model_type(self) -> str:
        return self.model_type

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return handle_vlm_calib_dataset(self, dataset, device, self.CALIB_MODEL_LABEL)

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        yield from generate_vlm_model_visit(self, model)

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        yield from generate_vlm_model_forward(self, model, inputs)

    def get_bake_names(self):
        return [], []


class Qwen3VLModelAdapterBase(  # pylint: disable=too-many-ancestors
    Qwen3VLAdapterCoreMixin,
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    QuaRotInterface,
):
    """Common base for Qwen3-VL and Qwen3-VL-MoE model adapters."""

    CHECK_QUAROT_TIE: bool = False
    DECODER_LAYER_CLS: Optional[Type[nn.Module]] = None
    DECODER_CONVERT_DTYPE: bool = False

    def build_text_ln_fuse_map(self, text_config) -> Dict[str, List[str]]:
        raise NotImplementedError

    def build_rotate_map(self, config, block_size: int):
        raise NotImplementedError

    def get_ln_fuse_map(self):
        return {}, self.build_text_ln_fuse_map(self.config.text_config)

    def get_rotate_map(self, block_size):
        if self.CHECK_QUAROT_TIE:
            from msmodelslim.model.qwen3_vl.quarot_utils import check_quarot_tie_word_embeddings

            check_quarot_tie_word_embeddings(self.config, self.CALIB_MODEL_LABEL)
        pre_run, rot_pairs = self.build_rotate_map(self.config, block_size)
        return [pre_run], list(rot_pairs.values())

    def _on_decoder_layer_loaded(self, _decoder: nn.Module, _layer_idx: int) -> None:
        pass

    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        return load_qwen3_vl_decoder_layer(
            self,
            model,
            name,
            idx,
            self.DECODER_LAYER_CLS,
            convert_dtype=self.DECODER_CONVERT_DTYPE,
            on_loaded=self._on_decoder_layer_loaded,
        )
