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
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import List, Any, Generator, Tuple, Dict
from unittest.mock import patch

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from msmodelslim.core.const import DeviceType
from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.graph import AdapterConfig, MappingConfig, FusionConfig
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.model.interface_hub import (
    ModelSlimPipelineInterfaceV1,
    LayerWiseOffloadOptionalInterface,
    AscendV1SaveInterface,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    QuaRotInterface,
)
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import (
    get_valid_read_path,
    json_safe_load,
    MAX_READ_FILE_SIZE_32G,
    safe_copy_file,
)

from .convert_mxfp4_to_bf16 import (
    auto_convert_module_mxfp4_to_bf16,
    replace_compressed_linear_with_bf16,
)
from msmodelslim.model.common.utils import _get_expert_range

from .ep_patches import apply_kimi_k3_ep_patches
from .runtime_patches import apply_kimi_k3_runtime_patches


@contextmanager
def default_dtype(dtype):
    """自定义默认 dtype 上下文管理器"""
    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(original_dtype)


@logger_setter()
class KimiK3ModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    LayerWiseOffloadOptionalInterface,
    AscendV1SaveInterface,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    QuaRotInterface,
):
    """Kimi-K3 VLM MoE adapter with EP monkey-patch + offline QuaRot.

    EP uses ``ep_patches`` on weight-dir ``KimiSparseMoeBlock`` (from_config).
    QuaRot maps (incl. ``rot_latent`` + ``_get_expert_range``) come from the
    verified msmodelslim rotation path; mm_projector gets Identity ``rot_proj``.
    """

    # Per-matrix switches for get_rotate_map (disable to skip that RotatePair).
    # Note: rot_uv dropped — mla_use_output_gate breaks offline V/o_proj Hadamard cancel.
    enable_rot = True
    enable_rot_b_proj = True
    enable_rot_kv_b_proj = True
    enable_rot_latent = True

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._processor = None
        self._tokenizer = None
        super().__init__(model_type, model_path, trust_remote_code)

    def get_model_pedigree(self) -> str:
        return "kimi_k3"

    def get_model_type(self) -> str:
        return self.model_type

    def get_layer_wise_offload_device(self):
        # Prefer meta so layer-wise runner can drop finished layers from host memory.
        return "meta"

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """Handle multimodal Kimi-K3 calibration dataset (image + text)."""
        try:
            self._processor = AutoProcessor.from_pretrained(  # nosec B615
                self.model_path,
                trust_remote_code=self.trust_remote_code,
                local_files_only=True,
            )
        except Exception as e:
            get_logger().warning(
                "AutoProcessor load failed from %s, try tokenizer fallback: %s",
                self.model_path,
                str(e),
            )
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
                    self.model_path,
                    trust_remote_code=self.trust_remote_code,
                    local_files_only=True,
                )
            except Exception as e_tokenizer:
                raise UnsupportedError(
                    f"Failed to load processor/tokenizer from model_path={self.model_path}.",
                    action=(
                        "Ensure model directory contains processor/tokenizer files "
                        f"(preprocessor_config.json, tiktoken.model). "
                        f"processor_error={e}; tokenizer_error={e_tokenizer}"
                    ),
                ) from e_tokenizer

            raise UnsupportedError(
                "Kimi-K3 multimodal calibration requires AutoProcessor, but only tokenizer is available.",
                action=(
                    "Provide processor assets in model_path "
                    "(preprocessor_config.json and corresponding remote code)."
                ),
            ) from e

        for item in dataset:
            if item.image is None or item.text is None:
                raise UnsupportedError(
                    "Kimi-K3 adapter requires both image and text for calibration.",
                    action="Use multimodal (image+text) data only.",
                )

        processed_data = []
        for item in tqdm(dataset, desc="Processing Kimi-K3 calibration dataset"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": get_valid_read_path(item.image)},
                        {"type": "text", "text": item.text},
                    ],
                }
            ]
            inputs = self._processor(messages=messages, return_tensors="pt")
            processed_item = self._collect_inputs_to_device(
                inputs,
                device,
                keys=["input_ids", "pixel_values", "grid_thws", "attention_mask"],
                defaults={},
            )
            processed_data.append(processed_item)

        get_logger().info("Kimi-K3 dataset preprocessing finished, samples=%d", len(processed_data))
        return processed_data

    def _strip_quantization_config(self) -> None:
        """Drop compressed-tensors metadata so HF builds plain Linear modules.

        Weights are loaded manually via ``_get_state_dict`` / mxfp4 dequant.
        Keeping quantization_config would force ``from_pretrained`` to scan the
        full ~500k-key index (O(n^2) unexpected-key filtering) and run
        ``compress_model`` / ``cast_to_fp4``.
        """
        for cfg in (self.config, getattr(self.config, "text_config", None)):
            if cfg is None or not hasattr(cfg, "quantization_config"):
                continue
            try:
                delattr(cfg, "quantization_config")
            except AttributeError:
                cfg.quantization_config = None

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """Load vision + 1 decoder layer; remaining layers load on demand."""
        with default_dtype(torch.bfloat16):
            origin_layers = self.config.text_config.num_hidden_layers
            get_logger().info(
                "Model with %d text layers + %d vision layers",
                origin_layers,
                self.config.vision_config.vt_num_hidden_layers,
            )
            self.config.text_config.num_hidden_layers = 1
            self.config.use_cache = False
            self._strip_quantization_config()

            self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

            get_logger().info(
                "Building vision encoder and first text decoder layer from config "
                "(skip HF weight index remap)..."
            )
            self.config._attn_implementation = "eager"
            self.config.text_config._attn_implementation = "eager"
            self.config.vision_config._attn_implementation = "eager"

            # EP must patch KimiSparseMoeBlock before any MoE layer is constructed.
            apply_kimi_k3_ep_patches(model_path=str(self.model_path))

            # from_config + manual shard load avoids transformers matching the
            # full 93-layer mxfp4 index against a 1-layer skeleton.
            with patch.object(nn.Linear, "reset_parameters", lambda _self: None):
                model = AutoModelForCausalLM.from_config(
                    self.config,
                    trust_remote_code=self.trust_remote_code,
                    attn_implementation="eager",
                )
            # Catch transformers_modules.* imports that happened during from_config.
            apply_kimi_k3_ep_patches(model_path=str(self.model_path))

            self.config.text_config.num_hidden_layers = origin_layers
            self.config.text_config._attn_implementation = "eager"
            self.config.vision_config._attn_implementation = "eager"

            get_logger().info("Loading weights for vision encoder, first decoder layer, and lm_head...")
            state_dict = self._get_state_dict(model)
            self._load_state_dict_compatible(model, state_dict)
            # mxfp4-pack-quantized -> bf16 before linear_quant
            auto_convert_module_mxfp4_to_bf16("", model, str(self.model_path))

            model.vision_tower = replace_compressed_linear_with_bf16(
                model.vision_tower, "vision_tower", str(self.model_path)
            )
            if model.mm_projector is not None:
                model.mm_projector = replace_compressed_linear_with_bf16(
                    model.mm_projector, "mm_projector", str(self.model_path)
                )
            model.language_model.lm_head = replace_compressed_linear_with_bf16(
                model.language_model.lm_head, "language_model.lm_head", str(self.model_path)
            )

            # NPU-safe KDA + EP (do not edit weight-dir modeling_*.py).
            apply_kimi_k3_runtime_patches(model)
            apply_kimi_k3_ep_patches(model_path=str(self.model_path))
            # QuaRot: Identity rot_proj so VLM path shares residual rotation with embed.
            self._patch_mm_projector_rot_proj(model)

            model.eval()

            if hasattr(model.config.text_config, "num_attention_heads"):
                model.config.num_attention_heads = model.config.text_config.num_attention_heads
            if hasattr(model.config.text_config, "num_key_value_heads"):
                model.config.num_key_value_heads = model.config.text_config.num_key_value_heads

            get_logger().info(
                "Model initialized with %d layers (1 loaded, others on-demand)", origin_layers
            )
            return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        get_logger().info("Processing vision encoder...")
        yield ProcessRequest(name="vision_tower", module=model.vision_tower, args=(), kwargs={})

        get_logger().info("Processing mm_projector...")
        yield ProcessRequest(name="mm_projector", module=model.mm_projector, args=(), kwargs={})

        get_logger().info("Processing text decoder layers...")
        yield from generated_decoder_layer_visit_func(
            model, transformer_blocks=self.generate_decoder_layer(model)
        )

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """Layer-wise forward matching KimiK3ForConditionalGeneration + KimiLinearModel."""
        sample = inputs[0] if isinstance(inputs, list) else inputs

        input_ids = sample["input_ids"]
        attention_mask = sample.get("attention_mask", None)
        pixel_values = sample.get("pixel_values", None)
        grid_thws = sample.get("grid_thws", None)

        language_model = model.language_model
        backbone = language_model.model
        inputs_embeds = backbone.embed_tokens(input_ids)

        if pixel_values is not None:
            pixel_values = pixel_values.to(model.vision_tower.patch_embed.proj.weight.dtype)

        if pixel_values is None or len(pixel_values) == 0 or input_ids.shape[1] == 1:
            position_ids = (
                torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0).expand_as(input_ids)
            )
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
        else:
            image_features = yield ProcessRequest(
                name="vision_tower",
                module=model.vision_tower,
                args=(pixel_values,),
                kwargs={"grid_thws": grid_thws} if grid_thws is not None else {},
            )
            if model.mm_projector is not None:
                image_features = yield ProcessRequest(
                    name="mm_projector",
                    module=model.mm_projector,
                    args=(image_features,),
                    kwargs={},
                )
            inputs_embeds = inputs_embeds.to(image_features[0].dtype)
            inputs_embeds, attention_mask, _, position_ids = model._merge_input_ids_with_image_features(
                image_features=image_features,
                inputs_embeds=inputs_embeds,
                input_ids=input_ids,
                attention_mask=attention_mask if attention_mask is not None else torch.ones_like(input_ids),
                labels=None,
            )

        cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=backbone.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )
        linear_attn_mask = backbone._update_linear_attn_mask(attention_mask, cache_position)

        use_attn_residuals = getattr(backbone, "use_attn_residuals", False)
        hidden_states = inputs_embeds
        block_residual = None
        if use_attn_residuals:
            block_residual = hidden_states.new_zeros(
                hidden_states.shape[0] * hidden_states.shape[1],
                0,
                hidden_states.shape[2],
            )

        for name, layer in self.generate_decoder_layer(model):
            if dist.is_initialized():
                dist.barrier()

            layer_mask = linear_attn_mask if getattr(layer, "is_linear_attn", False) else causal_mask
            kwargs = {
                "attention_mask": layer_mask,
                "position_ids": position_ids,
                "past_key_values": None,
                "output_attentions": False,
                "use_cache": False,
                "cache_position": cache_position,
            }
            if use_attn_residuals:
                kwargs["block_residual"] = block_residual

            layer_out = yield ProcessRequest(name=name, module=layer, args=(hidden_states,), kwargs=kwargs)
            if use_attn_residuals:
                hidden_states, block_residual = layer_out
            else:
                hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        num_layers = self.config.text_config.num_hidden_layers
        for layer_idx in range(num_layers):
            name = f"language_model.model.layers.{layer_idx}"
            layer = self._load_decoder_if_not_exist(model, name, layer_idx)
            yield name, layer

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        model.config.use_cache = need_kv_cache
        if hasattr(model, "language_model") and hasattr(model.language_model, "config"):
            model.language_model.config.use_cache = need_kv_cache
        get_logger().info("KV cache %s", "enabled" if need_kv_cache else "disabled")

    def _patch_mm_projector_rot_proj(self, model: nn.Module) -> None:
        """Append Identity Linear rot_proj after mm_projector so QuaRot can left_rot it."""
        mm = getattr(model, "mm_projector", None)
        if mm is None or hasattr(mm, "rot_proj"):
            return

        hidden = self.config.text_config.hidden_size
        rot_proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            rot_proj.weight.copy_(
                torch.eye(hidden, dtype=rot_proj.weight.dtype, device=rot_proj.weight.device)
            )
        mm.add_module("rot_proj", rot_proj)

        orig_forward = mm.forward

        def forward_with_rot(self, x, *args, **kwargs):
            # Must accept `self`: assigned via __get__ as a bound method.
            out = orig_forward(x, *args, **kwargs)
            if isinstance(out, (list, tuple)):
                return type(out)(self.rot_proj(t) for t in out)
            return self.rot_proj(out)

        mm.forward = forward_with_rot.__get__(mm, type(mm))
        get_logger().info("Patched mm_projector.rot_proj (Linear %d->%d, eye init)", hidden, hidden)

    def _text_cfg(self):
        return self.config.text_config

    def _num_layers(self) -> int:
        return self._text_cfg().num_hidden_layers

    def _is_kda(self, layer_idx: int) -> bool:
        return self._is_kda_layer(layer_idx)

    def _is_dense_mlp(self, layer_idx: int) -> bool:
        return layer_idx < getattr(self._text_cfg(), "first_k_dense_replace", 1)

    def _use_attn_residuals(self) -> bool:
        return getattr(self._text_cfg(), "attn_res_block_size", None) is not None

    def _kda_use_full_rank_gate(self) -> bool:
        lac = getattr(self._text_cfg(), "linear_attn_config", None) or {}
        return bool(lac.get("use_full_rank_gate", False))

    def _latent_moe_use_norm(self) -> bool:
        cfg = self._text_cfg()
        return (
            getattr(cfg, "routed_expert_hidden_size", None) is not None
            and bool(getattr(cfg, "latent_moe_use_norm", False))
        )

    def get_ln_fuse_map(self):
        """Norm -> Linear fuse map for offline QuaRot (step 1)."""
        cfg = self._text_cfg()
        ln_linear_map = {}
        num_layers = self._num_layers()
        use_attn_res = self._use_attn_residuals()
        use_full_rank_gate = self._kda_use_full_rank_gate()
        mla_use_output_gate = getattr(cfg, "mla_use_output_gate", False)
        latent_moe_use_norm = getattr(cfg, "latent_moe_use_norm", False)

        for layer_idx in range(num_layers):
            prefix = f"language_model.model.layers.{layer_idx}"

            if self._is_kda(layer_idx):
                targets = [
                    f"{prefix}.self_attn.q_proj",
                    f"{prefix}.self_attn.k_proj",
                    f"{prefix}.self_attn.v_proj",
                    f"{prefix}.self_attn.f_a_proj",
                    f"{prefix}.self_attn.b_proj",
                ]
                if use_full_rank_gate:
                    targets.append(f"{prefix}.self_attn.g_proj")
                else:
                    targets.append(f"{prefix}.self_attn.g_a_proj")
            else:
                targets = [
                    f"{prefix}.self_attn.q_a_proj",
                    f"{prefix}.self_attn.kv_a_proj_with_mqa",
                ]
                if mla_use_output_gate:
                    targets.append(f"{prefix}.self_attn.g_proj")
            ln_linear_map[f"{prefix}.input_layernorm"] = targets

            if not self._is_kda(layer_idx):
                ln_linear_map[f"{prefix}.self_attn.q_a_layernorm"] = [f"{prefix}.self_attn.q_b_proj"]
                ln_linear_map[f"{prefix}.self_attn.kv_a_layernorm"] = [f"{prefix}.self_attn.kv_b_proj"]

            if self._is_dense_mlp(layer_idx):
                ln_linear_map[f"{prefix}.post_attention_layernorm"] = [
                    f"{prefix}.mlp.gate_proj",
                    f"{prefix}.mlp.up_proj",
                ]
            else:
                moe = f"{prefix}.block_sparse_moe"
                post_targets = [
                    f"{moe}.gate",
                    f"{moe}.shared_experts.gate_proj",
                    f"{moe}.shared_experts.up_proj",
                    f"{moe}.routed_expert_down_proj",
                ]
                ln_linear_map[f"{prefix}.post_attention_layernorm"] = post_targets
                if latent_moe_use_norm:
                    ln_linear_map[f"{moe}.routed_expert_norm"] = [f"{moe}.routed_expert_up_proj"]

            if use_attn_res:
                ln_linear_map[f"{prefix}.self_attention_res_norm"] = [f"{prefix}.self_attention_res_proj"]
                ln_linear_map[f"{prefix}.mlp_res_norm"] = [f"{prefix}.mlp_res_proj"]

        pre_run_fused_ln = {
            "language_model.model.norm": ["language_model.lm_head"],
        }
        if use_attn_res:
            pre_run_fused_ln["language_model.model.output_attn_res_norm"] = [
                "language_model.model.output_attn_res_proj"
            ]

        return pre_run_fused_ln, ln_linear_map

    def get_bake_names(self):
        return [], []

    def get_rotate_map(self, block_size):
        """Weight rotate map; ``rot_latent`` only maps local EP experts via ``_get_expert_range``."""
        cfg = self._text_cfg()
        num_layers = self._num_layers()
        hidden_size = cfg.hidden_size
        use_attn_res = self._use_attn_residuals()
        use_full_rank_gate = self._kda_use_full_rank_gate()
        mla_use_output_gate = getattr(cfg, "mla_use_output_gate", False)
        q_lora_rank = cfg.q_lora_rank
        kv_lora_rank = cfg.kv_lora_rank
        qk_rope_head_dim = cfg.qk_rope_head_dim
        h_lat = getattr(cfg, "routed_expert_hidden_size", None)

        rot_pairs = {}
        pre_run_pairs = []

        if self.enable_rot:
            rot = QuaRotInterface.get_rotate_command(
                size=hidden_size,
                mode=QuaRotInterface.QuaRotMode.HADAMARD,
                block_size=block_size,
            )
            pre_left, pre_right = {}, {}
            pre_right["language_model.model.embed_tokens"] = rot
            pre_left["mm_projector.rot_proj"] = rot
            pre_right["language_model.lm_head"] = rot
            if use_attn_res:
                pre_right["language_model.model.output_attn_res_proj"] = rot
            pre_run_pairs.append(QuaRotInterface.RotatePair(left_rot=pre_left, right_rot=pre_right))

            left_rot, right_rot = {}, {}
            for layer_idx in range(num_layers):
                prefix = f"language_model.model.layers.{layer_idx}"
                attn = f"{prefix}.self_attn"

                if self._is_kda(layer_idx):
                    right_rot[f"{attn}.q_proj"] = rot
                    right_rot[f"{attn}.k_proj"] = rot
                    right_rot[f"{attn}.v_proj"] = rot
                    right_rot[f"{attn}.f_a_proj"] = rot
                    right_rot[f"{attn}.b_proj"] = rot
                    if use_full_rank_gate:
                        right_rot[f"{attn}.g_proj"] = rot
                    else:
                        right_rot[f"{attn}.g_a_proj"] = rot
                else:
                    right_rot[f"{attn}.q_a_proj"] = rot
                    right_rot[f"{attn}.kv_a_proj_with_mqa"] = rot
                    if mla_use_output_gate:
                        right_rot[f"{attn}.g_proj"] = rot
                left_rot[f"{attn}.o_proj"] = rot

                if self._is_dense_mlp(layer_idx):
                    right_rot[f"{prefix}.mlp.gate_proj"] = rot
                    right_rot[f"{prefix}.mlp.up_proj"] = rot
                    left_rot[f"{prefix}.mlp.down_proj"] = rot
                else:
                    moe = f"{prefix}.block_sparse_moe"
                    right_rot[f"{moe}.gate"] = rot
                    right_rot[f"{moe}.shared_experts.gate_proj"] = rot
                    right_rot[f"{moe}.shared_experts.up_proj"] = rot
                    left_rot[f"{moe}.shared_experts.down_proj"] = rot
                    right_rot[f"{moe}.routed_expert_down_proj"] = rot
                    left_rot[f"{moe}.routed_expert_up_proj"] = rot

                if use_attn_res:
                    right_rot[f"{prefix}.self_attention_res_proj"] = rot
                    right_rot[f"{prefix}.mlp_res_proj"] = rot

            rot_pairs["rot"] = QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)

        if self.enable_rot_b_proj:
            rot_b_proj = QuaRotInterface.get_rotate_command(
                size=q_lora_rank,
                mode=QuaRotInterface.QuaRotMode.BLOCK_HADAMARD_SHIFTED,
                block_size=block_size,
            )
            left_b, right_b = {}, {}
            for layer_idx in range(num_layers):
                if self._is_kda(layer_idx):
                    continue
                attn = f"language_model.model.layers.{layer_idx}.self_attn"
                left_b[f"{attn}.q_a_proj"] = rot_b_proj
                right_b[f"{attn}.q_b_proj"] = rot_b_proj
            rot_pairs["rot_b_proj"] = QuaRotInterface.RotatePair(left_rot=left_b, right_rot=right_b)

        if self.enable_rot_kv_b_proj:
            rot_kv = QuaRotInterface.get_rotate_command(
                size=kv_lora_rank,
                mode=QuaRotInterface.QuaRotMode.HADAMARD,
                block_size=block_size,
            )
            left_kv, right_kv = {}, {}
            for layer_idx in range(num_layers):
                if self._is_kda(layer_idx):
                    continue
                attn = f"language_model.model.layers.{layer_idx}.self_attn"
                left_kv[f"{attn}.kv_a_proj_with_mqa"] = [
                    rot_kv,
                    torch.eye(qk_rope_head_dim, dtype=rot_kv.dtype, device=rot_kv.device),
                ]
                right_kv[f"{attn}.kv_b_proj"] = rot_kv
            rot_pairs["rot_kv_b_proj"] = QuaRotInterface.RotatePair(left_rot=left_kv, right_rot=right_kv)

        # EP coupling: only rotate experts present on this rank (None slots elsewhere).
        if self.enable_rot_latent and h_lat is not None:
            rot_latent = QuaRotInterface.get_rotate_command(
                size=h_lat,
                mode=QuaRotInterface.QuaRotMode.HADAMARD,
                block_size=block_size,
            )
            left_lat, right_lat = {}, {}
            for layer_idx in range(num_layers):
                if self._is_dense_mlp(layer_idx):
                    continue
                moe = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
                left_lat[f"{moe}.routed_expert_down_proj"] = rot_latent
                right_lat[f"{moe}.routed_expert_up_proj"] = rot_latent
                expert_start, expert_end = _get_expert_range(cfg)
                for expert_idx in range(expert_start, expert_end):
                    expert = f"{moe}.experts.{expert_idx}"
                    right_lat[f"{expert}.w1"] = rot_latent
                    right_lat[f"{expert}.w3"] = rot_latent
                    left_lat[f"{expert}.w2"] = rot_latent
            rot_pairs["rot_latent"] = QuaRotInterface.RotatePair(left_rot=left_lat, right_rot=right_lat)

        return pre_run_pairs, list(rot_pairs.values())

    def _is_kda_layer(self, layer_idx: int) -> bool:
        text_cfg = self.config.text_config
        if hasattr(text_cfg, "is_kda_layer"):
            return bool(text_cfg.is_kda_layer(layer_idx))
        lac = getattr(text_cfg, "linear_attn_config", None) or {}
        kda_layers = lac.get("kda_layers") or []
        return (layer_idx + 1) in kda_layers

    def _mla_subgraph_configs(self, layer_idx: int) -> List[AdapterConfig]:
        """IterSmooth mappings for MLA (full-attn) layers."""
        prefix = f"language_model.model.layers.{layer_idx}"
        text_cfg = self.config.text_config
        attn = f"{prefix}.self_attn"
        input_ln_targets = [
            f"{attn}.q_a_proj",
            f"{attn}.kv_a_proj_with_mqa",
        ]
        if getattr(text_cfg, "mla_use_output_gate", False):
            input_ln_targets.append(f"{attn}.g_proj")
        return [
            AdapterConfig(
                subgraph_type="ov",
                mapping=MappingConfig(
                    source=f"{attn}.kv_b_proj",
                    targets=[f"{attn}.o_proj"],
                ),
                extra_config={"group_method": "max"},
                fusion=FusionConfig(
                    fusion_type="kv",
                    num_attention_heads=text_cfg.num_attention_heads,
                    num_key_value_heads=text_cfg.num_key_value_heads,
                    custom_config={
                        "qk_nope_head_dim": text_cfg.qk_nope_head_dim,
                        "v_head_dim": text_cfg.v_head_dim,
                    },
                ),
            ),
            AdapterConfig(
                subgraph_type="norm-linear",
                mapping=MappingConfig(
                    source=f"{prefix}.input_layernorm",
                    targets=input_ln_targets,
                ),
            ),
            AdapterConfig(
                subgraph_type="norm-linear",
                mapping=MappingConfig(
                    source=f"{attn}.q_a_layernorm",
                    targets=[f"{attn}.q_b_proj"],
                ),
            ),
            # kv_a_layernorm→kv_b is in get_ln_fuse_map for QuaRot; IterSmooth keeps
            # ov(kv_b→o) instead (DeepSeek / Kimi-K2 convention) to avoid dual scales on kv_b.
        ]

    def _kda_subgraph_configs(self, layer_idx: int) -> List[AdapterConfig]:
        """IterSmooth mappings for KDA (linear-attn) layers."""
        prefix = f"language_model.model.layers.{layer_idx}"
        attn = f"{prefix}.self_attn"
        input_ln_targets = [
            f"{attn}.q_proj",
            f"{attn}.k_proj",
            f"{attn}.v_proj",
            f"{attn}.f_a_proj",
            f"{attn}.b_proj",
        ]
        if self._kda_use_full_rank_gate():
            input_ln_targets.append(f"{attn}.g_proj")
        else:
            input_ln_targets.append(f"{attn}.g_a_proj")
        configs: List[AdapterConfig] = [
            AdapterConfig(
                subgraph_type="norm-linear",
                mapping=MappingConfig(
                    source=f"{prefix}.input_layernorm",
                    targets=input_ln_targets,
                ),
            ),
            AdapterConfig(
                subgraph_type="linear-linear",
                mapping=MappingConfig(
                    source=f"{attn}.f_a_proj",
                    targets=[f"{attn}.f_b_proj"],
                ),
            ),
        ]
        # Low-rank output gate: g_a→g_b mirrors f_a→f_b.
        if not self._kda_use_full_rank_gate():
            configs.append(
                AdapterConfig(
                    subgraph_type="linear-linear",
                    mapping=MappingConfig(
                        source=f"{attn}.g_a_proj",
                        targets=[f"{attn}.g_b_proj"],
                    ),
                )
            )
        return configs

    def _ffn_subgraph_configs(self, layer_idx: int) -> List[AdapterConfig]:
        """IterSmooth FFN/MoE mappings (up-down + latent MoE norm-linear).

        ``post_attention_layernorm`` consumers stay in ``get_ln_fuse_map`` only
        (QuaRot); DeepSeek / Kimi-K2 / MiniMax IterSmooth does not smooth that Norm.
        """
        prefix = f"language_model.model.layers.{layer_idx}"
        configs: List[AdapterConfig] = []

        if self._is_dense_mlp(layer_idx):
            configs.append(
                AdapterConfig(
                    subgraph_type="up-down",
                    mapping=MappingConfig(
                        source=f"{prefix}.mlp.up_proj",
                        targets=[f"{prefix}.mlp.down_proj"],
                    ),
                )
            )
            return configs

        moe = f"{prefix}.block_sparse_moe"
        # Shared experts (KimiMLP naming)
        configs.append(
            AdapterConfig(
                subgraph_type="up-down",
                mapping=MappingConfig(
                    source=f"{moe}.shared_experts.up_proj",
                    targets=[f"{moe}.shared_experts.down_proj"],
                ),
            )
        )

        # Latent MoE: norm before routed_expert_up_proj
        if self._latent_moe_use_norm():
            configs.append(
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(
                        source=f"{moe}.routed_expert_norm",
                        targets=[f"{moe}.routed_expert_up_proj"],
                    ),
                )
            )

        # Routed experts: w3 (up) -> w2 (down); EP ranks only map local experts.
        expert_start, expert_end = _get_expert_range(self._text_cfg())
        for expert in range(expert_start, expert_end):
            configs.append(
                AdapterConfig(
                    subgraph_type="up-down",
                    mapping=MappingConfig(
                        source=f"{moe}.experts.{expert}.w3",
                        targets=[f"{moe}.experts.{expert}.w2"],
                    ),
                )
            )
        return configs

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """Subgraph mappings for IterSmooth (also usable by FlexSmooth).

        Norm-linear targets for a shared Norm must list every Linear that consumes
        that Norm output (same completeness rule as ``get_ln_fuse_map``), otherwise
        absorbing scales into the Norm breaks unlisted branches.

        AttnRes norms and ``post_attention_layernorm`` are QuaRot-only
        (``get_ln_fuse_map``); they are intentionally omitted here.
        """
        adapter_config: List[AdapterConfig] = []
        num_layers = self._num_layers()
        for layer_idx in range(num_layers):
            if self._is_kda_layer(layer_idx):
                adapter_config.extend(self._kda_subgraph_configs(layer_idx))
            else:
                adapter_config.extend(self._mla_subgraph_configs(layer_idx))
            adapter_config.extend(self._ffn_subgraph_configs(layer_idx))
        get_logger().info(
            "Built %d IterSmooth subgraph configs for %d layers",
            len(adapter_config),
            num_layers,
        )
        return adapter_config

    def ascendv1_save_module_preprocess(
        self, prefix: str, module: nn.Module, model: nn.Module
    ) -> Tuple[str, nn.Module]:
        """Pad ``A_log`` back to float-ckpt layout ``[head_dim]`` before write.

        Runtime uses ``[num_heads]`` (FLA); released float weights store ``[head_dim]``
        with a zero tail. Quantized / converted dumps must match the float shape.
        """
        a_log = getattr(module, "A_log", None)
        if not isinstance(a_log, nn.Parameter) or a_log.ndim != 1:
            return prefix, module

        head_dim = getattr(module, "head_dim", None)
        if head_dim is None:
            text_cfg = getattr(self.config, "text_config", self.config)
            lac = getattr(text_cfg, "linear_attn_config", None)
            if isinstance(lac, dict):
                head_dim = lac.get("head_dim")
        if head_dim is None:
            return prefix, module

        target = int(head_dim)
        if a_log.numel() >= target:
            return prefix, module

        padded = a_log.detach().new_zeros(target)
        padded[: a_log.numel()] = a_log.detach()
        module.A_log = nn.Parameter(padded, requires_grad=False)
        get_logger().info(
            "Padded %s.A_log from %s to %s to match float checkpoint layout.",
            prefix,
            tuple(a_log.shape),
            (target,),
        )
        return prefix, module

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        tiktoken_file = os.path.join(self.model_path, "tiktoken.model")
        if os.path.isfile(tiktoken_file):
            dest_file = os.path.join(save_directory, "tiktoken.model")
            safe_copy_file(src_path=tiktoken_file, dest_path=dest_file)
            os.chmod(dest_file, int("600", 8))

    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data["weight_map"]

    def _get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
        weight_map = self._get_weight_map()
        param_names = [name for name, _ in module.named_parameters()]

        file_groups = defaultdict(list)
        for param_name in param_names:
            full_name = f"{prefix}.{param_name}" if prefix else param_name
            if full_name in weight_map:
                file_groups[weight_map[full_name]].append(param_name)

        state_dict = {}
        for file_name, names in tqdm(file_groups.items(), desc=f"Loading {prefix}", leave=False):
            file_path = get_valid_read_path(
                os.path.join(self.model_path, file_name),
                extensions="safetensors",
                size_max=MAX_READ_FILE_SIZE_32G,
            )
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for param_name in names:
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    state_dict[param_name] = f.get_tensor(full_name)
        return state_dict

    def _load_state_dict_compatible(self, module: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load weights while tolerating known ckpt/code shape skew.

        Released Kimi-K3 checkpoints store ``self_attn.A_log`` as ``[head_dim]`` (128),
        while ``KimiDeltaAttention`` (modeling_kimi / modeling_kimi_linear) / FLA
        expect ``[num_heads]`` (96). ``strict=False`` does not ignore size mismatches,
        so we adapt or skip.
        """
        model_sd = module.state_dict()
        adapted: Dict[str, torch.Tensor] = {}
        for name, tensor in state_dict.items():
            if name not in model_sd:
                adapted[name] = tensor
                continue
            target = model_sd[name]
            if tuple(tensor.shape) == tuple(target.shape):
                adapted[name] = tensor
                continue

            # A_log: ckpt [head_dim] vs model [num_heads] — keep FLA-compatible prefix.
            if name.endswith("A_log") and tensor.ndim == 1 and target.ndim == 1:
                if tensor.numel() >= target.numel():
                    adapted[name] = tensor[: target.numel()].contiguous()
                    get_logger().warning(
                        "Adapted %s from ckpt %s to model %s (slice prefix for FLA num_heads).",
                        name,
                        tuple(tensor.shape),
                        tuple(target.shape),
                    )
                    continue

            get_logger().warning(
                "Skip mismatched weight %s: ckpt %s vs model %s",
                name,
                tuple(tensor.shape),
                tuple(target.shape),
            )

        incompatible = module.load_state_dict(adapted, strict=False)
        if incompatible.missing_keys:
            get_logger().debug("Missing keys after compatible load: %d", len(incompatible.missing_keys))
        if incompatible.unexpected_keys:
            get_logger().debug("Unexpected keys after compatible load: %d", len(incompatible.unexpected_keys))

    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        try:
            decoder = model.get_submodule(name)
            try:
                _ = decoder.input_layernorm.weight.device
                get_logger().debug("Layer %d already loaded", idx)
                return decoder
            except RuntimeError:
                pass
        except AttributeError:
            pass

        get_logger().info("Loading decoder layer %d...", idx)
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None), default_dtype(torch.bfloat16):
            module_list: nn.ModuleList = model.language_model.model.layers
            layer_cls = None
            if len(module_list) > 0 and module_list[0] is not None:
                layer_cls = module_list[0].__class__
            if layer_cls is None:
                raise UnsupportedError(
                    "Failed to infer decoder layer class from loaded model.",
                    action=(
                        "Ensure model_path contains complete remote model code and "
                        "the first decoder layer can be initialized via from_pretrained."
                    ),
                )

            decoder = layer_cls(self.config.text_config, layer_idx=idx)
            state_dict = self._get_state_dict(decoder, prefix=name)
            self._load_state_dict_compatible(decoder, state_dict)
            auto_convert_module_mxfp4_to_bf16(name, decoder, str(self.model_path))
            decoder.eval()

            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder

            get_logger().info("Decoder layer %d loaded successfully", idx)
        return decoder
