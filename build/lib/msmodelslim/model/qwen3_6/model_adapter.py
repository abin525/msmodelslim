# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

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
"""
Qwen3.6 Dense VLM Framework Adapter

Multi-modal VLM adapter for Qwen3.6 dense models with:
- Standard full model loading (vision encoder + text decoder)
- Hybrid attention: linear_attention + full_attention layers (LLLF pattern)
- MTP (Multi-Token Prediction) layer support
- Multimodal calibration dataset handling
- IterSmooth and FlexSmoothQuant integration

Architecture:
    model.visual (VisionEncoder) - Vision encoder
    model.language_model (Qwen3_5TextModel)
        model.language_model.layers[i] (Qwen3_5DecoderLayer)
            - full_attention layers: self_attn (Qwen3_5FlashAttention2)
                q_proj, k_proj, v_proj, o_proj, q_norm, k_norm
            - linear_attention layers: linear_attn (Qwen3_5LinearAttention)
                in_proj_qkvz, out_proj
            - MLP: mlp (Qwen3_5MLP)
                gate_proj, up_proj, down_proj
    lm_head (nn.Linear)
"""

import os
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import List, Any, Generator, Tuple, Dict
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoProcessor

from msmodelslim.core.const import DeviceType
from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
)
from msmodelslim.model.interface_hub import (
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    ModelSlimPipelineInterfaceV1,
)
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.utils.exception import InvalidModelError, UnsupportedError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import get_valid_read_path, json_safe_load, MAX_READ_FILE_SIZE_32G

# pylint: disable=too-many-ancestors
# pylint: disable=too-many-lines


@contextmanager
def default_dtype(dtype):
    """Context manager to temporarily set the default torch dtype."""
    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(original_dtype)


@logger_setter()
class Qwen3_6ModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
):
    """
    V1 Framework adapter for Qwen3.6 Dense models.

    Key features:
    - Standard full model loading (vision encoder + text decoder)
    - Dense MLP (no MoE conversion needed)
    - Hybrid attention: linear_attention + full_attention layers
    - MTP (Multi-Token Prediction) layer support
    - Multimodal calibration dataset support

    Architecture:
        model.visual (VisionEncoder) - Vision encoder
        model.language_model.layers[i] (Qwen3_5DecoderLayer) - Text decoder layers
    """

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._processor = None
        self._tokenizer = None
        super().__init__(model_type, model_path, trust_remote_code)

    def _create_model_instance(self) -> nn.Module:
        """Create model instance using Qwen3_5ForConditionalGeneration (VLM)."""
        from transformers import Qwen3_5ForConditionalGeneration
        return Qwen3_5ForConditionalGeneration.from_pretrained(  # nosec B615
            self.model_path,
            config=self.config,
            trust_remote_code=False,
            torch_dtype="auto",
            local_files_only=True,
            device_map="cpu",
            attn_implementation='eager',
        ).eval()

    def get_model_pedigree(self) -> str:
        """Return model pedigree for best practice matching."""
        return 'qwen3_6'

    def get_model_type(self) -> str:
        """Return model type."""
        return self.model_type

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """
        Handle multimodal VLM calibration dataset.

        Supported sample structure (preferred):
            VlmCalibSample(text: str, image: Optional[str])

        Returns a list of processor-ready dicts for LayerWiseRunner.
        """
        self._processor = AutoProcessor.from_pretrained(  # nosec B615
            self.model_path, trust_remote_code=self.trust_remote_code, local_files_only=True
        )

        for item in dataset:
            is_dataclass = isinstance(item, VlmCalibSample)
            image_path = item.image if is_dataclass else item.get('image')
            text = item.text if is_dataclass else item.get('text')
            if image_path is None or text is None:
                raise UnsupportedError(
                    "Qwen3.6 adapter currently requires both image and text for calibration.",
                    action="Please use multimodal (image+text) calibration data.",
                )

        processed_data = []
        for item in tqdm(dataset, desc="Processing calibration dataset"):
            image_path = item.image if isinstance(item, VlmCalibSample) else item.get('image')
            text = item.text if isinstance(item, VlmCalibSample) else item.get('text')

            image_path = get_valid_read_path(image_path)
            content = [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": text},
            ]

            messages = [{"role": "user", "content": content}]

            inputs = self._processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )

            processed_item = self._collect_inputs_to_device(
                inputs,
                device,
                keys=[
                    'input_ids', 'attention_mask', 'position_ids', 'past_key_values',
                    'inputs_embeds', 'labels', 'pixel_values', 'pixel_values_videos',
                    'image_grid_thw', 'video_grid_thw', 'cache_position', 'logits_to_keep',
                ],
                defaults={'logits_to_keep': 0},
            )

            processed_data.append(processed_item)

        get_logger().info("Processed %d multimodal vlm samples", len(processed_data))
        return processed_data

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        Initialize model with vision encoder on CPU and text decoder with only 1 layer.

        Strategy:
            - Save original layer count
            - Temporarily set num_hidden_layers to 1
            - Load model with vision encoder + 1 text decoder layer
            - Restore original layer count
        """
        get_logger().info("Initializing Qwen3.6 Dense model with v1 framework (layer-wise loading)...")

        origin_layers = self.config.text_config.num_hidden_layers
        get_logger().info(
            "Model with %d text layers + %d vision layers",
            origin_layers, self.config.vision_config.depth
        )

        self.config.text_config.num_hidden_layers = 1
        self.config.use_cache = False

        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

        get_logger().info("Loading vision encoder and first text decoder layer...")
        model = self._create_model_instance()

        self.config.text_config.num_hidden_layers = origin_layers
        self.config.text_config._attn_implementation = 'eager'

        # Copy text_config attention heads to model.config for OV smoothing
        if hasattr(self.config.text_config, 'num_attention_heads'):
            model.config.num_attention_heads = self.config.text_config.num_attention_heads
            get_logger().info("Set model.config.num_attention_heads = %d", model.config.num_attention_heads)
        if hasattr(self.config.text_config, 'num_key_value_heads'):
            model.config.num_key_value_heads = self.config.text_config.num_key_value_heads
            get_logger().info("Set model.config.num_key_value_heads = %d", model.config.num_key_value_heads)

        get_logger().info("Model initialized with %d layers (1 loaded, others on-demand)", origin_layers)
        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """Generate model visit pipeline for layer-wise processing."""
        get_logger().info("Processing vision encoder...")
        yield ProcessRequest(name="model.visual", module=model.model.visual, args=(), kwargs={})

        get_logger().info("Processing text decoder layers...")
        yield from generated_decoder_layer_visit_func(
            model, transformer_blocks=self.generate_decoder_layer(model)
        )

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """Generate model forward pipeline for calibration."""
        from transformers.masking_utils import create_causal_mask

        if isinstance(inputs, list):
            sample = inputs[0]
        else:
            sample = inputs

        # Vision encoder forward
        pixel_values = sample['pixel_values']
        image_grid_thw = sample['image_grid_thw']

        vision_outputs = yield ProcessRequest(
            name="model.visual", module=model.model.visual,
            args=(pixel_values, image_grid_thw), kwargs={}
        )

        image_embeds = vision_outputs['pooler_output']

        # Prepare inputs for text decoder
        input_ids = sample['input_ids']
        attention_mask = sample['attention_mask']

        inputs_embeds = model.model.language_model.embed_tokens(input_ids)

        # Merge visual features into text embeddings
        if isinstance(image_embeds, (list, tuple)):
            image_embeds_cat = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        else:
            image_embeds_cat = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)

        image_mask = (input_ids == model.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds_cat)

        cache_position = torch.arange(0, inputs_embeds.shape[1], device=inputs_embeds.device)

        position_ids, rope_deltas = model.model.get_rope_index(
            input_ids=input_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask
        )

        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        causal_mask = create_causal_mask(
            config=model.config.text_config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=text_position_ids,
        )

        linear_attn_mask = attention_mask
        if cache_position[0] > 0 or (attention_mask is not None and torch.all(attention_mask == 1)):
            linear_attn_mask = None

        position_embeddings = model.model.language_model.rotary_emb(inputs_embeds, position_ids)

        # Process each decoder layer
        hidden_states = inputs_embeds
        for name, layer in self.generate_decoder_layer(model):
            layer_mask = (
                linear_attn_mask
                if getattr(layer, "layer_type", None) == "linear_attention"
                else causal_mask
            )
            hidden_states = yield ProcessRequest(
                name=name,
                module=layer,
                args=(hidden_states,),
                kwargs={
                    'attention_mask': layer_mask,
                    'position_ids': position_ids,
                    'cache_position': cache_position,
                    'position_embeddings': position_embeddings,
                    'past_key_values': None,
                },
            )

    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        """
        Generate decoder layers, loading them on-demand from safetensors.

        Only yields the 64 backbone layers. MTP layers are skipped during quantization
        as they contain only a small number of parameters and are not critical for quality.
        """
        num_layers = self.config.text_config.num_hidden_layers

        for layer_idx in range(num_layers):
            name = f"model.language_model.layers.{layer_idx}"
            layer = self._load_decoder_if_not_exist(model, name, layer_idx)
            yield name, layer

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """Enable/disable KV cache."""
        model.config.use_cache = need_kv_cache
        get_logger().info("KV cache %s", 'enabled' if need_kv_cache else 'disabled')

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """
        Generate adapter config for subgraph-based anti-outlier processing (iter_smooth).

        Qwen3.6 has hybrid attention architecture:
        - full_attention layers: self_attn (Qwen3_5FlashAttention2) with q_proj/k_proj/v_proj/o_proj
        - linear_attention layers: linear_attn (Qwen3_5GatedDeltaNet) with in_proj_qkv/in_proj_z/out_proj
        - Both types share the same MLP (gate_proj/up_proj/down_proj) and LayerNorm structure

        Subgraphs are created for ALL layers:
        - norm-linear: input_layernorm -> attention QKV (self_attn.* or linear_attn.in_proj_qkv/z)
        - norm-linear: post_attention_layernorm -> mlp gate_proj, up_proj
        - ov (full_attention only): self_attn.v_proj -> self_attn.o_proj
        - up-down: mlp.up_proj -> mlp.down_proj
        """
        adapter_config = []
        num_layers = self.config.text_config.num_hidden_layers
        layer_types = self.config.text_config.layer_types

        # for layer_idx in range(self.config.text_config.full_attention_interval-1, num_layers,self.config.text_config.full_attention_interval):
        
        for layer_idx in range(num_layers):
            layer_type = layer_types[layer_idx]
            
            if layer_type == "full_attention":
                # Full_attention: input_layernorm -> self_attn QKV
                norm_linear_qkv_mapping = MappingConfig(
                    source=f"model.language_model.layers.{layer_idx}.input_layernorm",
                    targets=[
                        f"model.language_model.layers.{layer_idx}.self_attn.k_proj",
                        f"model.language_model.layers.{layer_idx}.self_attn.q_proj",
                        f"model.language_model.layers.{layer_idx}.self_attn.v_proj",
                    ],
                )
                
                # OV fusion: self_attn.v_proj -> self_attn.o_proj
                ov_mapping = MappingConfig(
                    source=f"model.language_model.layers.{layer_idx}.self_attn.v_proj",
                    targets=[f"model.language_model.layers.{layer_idx}.self_attn.o_proj"],
                )
                
                adapter_config.extend([
                    AdapterConfig(
                        subgraph_type="norm-linear", mapping=norm_linear_qkv_mapping
                    ),
                    AdapterConfig(
                        subgraph_type="ov", mapping=ov_mapping,
                        extra_config={'group_method': 'max'}
                    ),
                ])
            
            
        

            # MLP: post_attention_layernorm -> gate_proj, up_proj (shared by both types)
            mlp_mapping = MappingConfig(
                source=f"model.language_model.layers.{layer_idx}.post_attention_layernorm",
                targets=[
                    f"model.language_model.layers.{layer_idx}.mlp.gate_proj",
                    f"model.language_model.layers.{layer_idx}.mlp.up_proj",
                ],
            )
                
            

            # Up-Down: up_proj -> down_proj (shared by both types)
            up_down_mapping = MappingConfig(
                source=f"model.language_model.layers.{layer_idx}.mlp.up_proj",
                targets=[f"model.language_model.layers.{layer_idx}.mlp.down_proj"],
            )
            
            adapter_config.extend([
                AdapterConfig(subgraph_type="norm-linear", mapping=mlp_mapping),
                AdapterConfig(subgraph_type="up-down", mapping=up_down_mapping),
            ])

        return adapter_config

    # ===== Layer loading =====

    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        """Get weight map from model.safetensors.index.json."""
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data['weight_map']

    def _get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
        """Load state dict for a specific module from safetensors files."""
        weight_map = self._get_weight_map()
        param_names = [name for name, _ in module.named_parameters()]

        file_groups = defaultdict(list)
        for param_name in param_names:
            full_name = f"{prefix}.{param_name}" if prefix else param_name
            if full_name in weight_map:
                file_name = weight_map[full_name]
                file_groups[file_name].append(param_name)

        state_dict = {}
        for file_name, names in tqdm(file_groups.items(), desc=f"Loading {prefix}", leave=False):
            file_path = os.path.join(self.model_path, file_name)
            file_path = get_valid_read_path(file_path, extensions='safetensors', size_max=MAX_READ_FILE_SIZE_32G)

            with safe_open(file_path, framework='pt', device='cpu') as f:
                for param_name in names:
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    state_dict[param_name] = f.get_tensor(full_name)

        return state_dict

    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        """
        Load a specific decoder layer from safetensors if not already loaded.

        Args:
            model: The model
            name: Full layer name (e.g., "model.language_model.layers.0")
            idx: Layer index

        Returns:
            Loaded decoder layer module
        """
        with patch.object(nn.Linear, 'reset_parameters', lambda _self: None), default_dtype(torch.bfloat16):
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
            get_logger().info('Creating decoder layer %d structure...', idx)

            module_list: nn.ModuleList = model.model.language_model.layers
            template_module = module_list[0]
            decoder = template_module.__class__(config=self.config.text_config, layer_idx=idx)

            state_dict = self._get_state_dict(decoder, prefix=name)
            decoder.load_state_dict(state_dict)
            decoder.eval()

            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder

            get_logger().info('Decoder layer %d loaded successfully', idx)

        return decoder

    # ===== Layer loading =====
