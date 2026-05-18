#!/usr/bin/env python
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

import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import List, Any, Generator, Tuple, Dict
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer, AutoModel
from transformers.masking_utils import create_causal_mask

from msmodelslim.core.const import DeviceType
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func
from msmodelslim.model.interface_hub import (
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    ModelSlimPipelineInterfaceV1,
    ModelInfoInterface,
)
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.processor.quarot import QuaRotInterface
from msmodelslim.utils.exception import InvalidModelError, UnsupportedError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import get_valid_read_path, json_safe_load, MAX_READ_FILE_SIZE_32G


@logger_setter()
class InternVL35ModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    FlexSmoothQuantInterface,
    IterSmoothInterface,
    QuaRotInterface,
):
    
    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._processor = None
        self._tokenizer = None
        self._img_context_token_id = None
        super().__init__(model_type, model_path, trust_remote_code)
    
    def get_model_pedigree(self) -> str:
        return 'internvl3_5'
    
    def get_model_type(self) -> str:
        return self.model_type
    
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
                local_files_only=True,
            )
            get_logger().info("Loaded AutoProcessor for InternVL3.5")
        except Exception as e:
            get_logger().warning(f"AutoProcessor load failed: {e}, falling back to tokenizer")
            self._processor = None
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
                local_files_only=True,
            )
        
        if self._tokenizer is None:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path,
                    trust_remote_code=self.trust_remote_code,
                    local_files_only=True,
                )
            except Exception as e:
                get_logger().warning(f"Failed to load tokenizer for vision-text fusion: {e}")
        
        if self._tokenizer is not None and self._img_context_token_id is None:
            self._img_context_token_id = self._tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
            get_logger().info(f"Set img_context_token_id = {self._img_context_token_id} for vision-text fusion")
        
        processed_data = []
        for item in tqdm(dataset, desc="Processing InternVL3.5 calibration dataset"):
            text = item.text
            image_path = getattr(item, 'image', None)
            
            if self._processor is not None:
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_path)} if image_path else {"type": "text", "text": text},
                        {"type": "text", "text": text}
                    ]
                }]
                
                inputs = self._processor(
                    messages=messages,
                    return_tensors="pt"
                )
                
                processed_item = self._collect_inputs_to_device(
                    inputs,
                    device,
                    keys=['input_ids', 'attention_mask', 'pixel_values'],
                    defaults={}
                )
                processed_item['image_flags'] = torch.tensor([[1]], dtype=torch.long).to(device) if image_path else torch.tensor([[0]], dtype=torch.long).to(device)
            else:
                img_start_token = '<img>'
                img_end_token = '</img>'
                img_context_token = '<IMG_CONTEXT>'
                
                num_patches = 1 if image_path else 0
                image_tokens = img_start_token + img_context_token * self.num_image_token * num_patches + img_end_token
                
                query = text
                if image_path:
                    query = image_tokens + '\n' + query
                
                model_inputs = self._tokenizer(query, return_tensors='pt', padding=True)
                
                processed_item = {
                    'input_ids': model_inputs['input_ids'].to(device),
                    'attention_mask': model_inputs['attention_mask'].to(device),
                    'pixel_values': torch.zeros(1, 3, 448, 448, dtype=torch.float32).to(device) if image_path else None,
                    'image_flags': torch.tensor([[1 if image_path else 0]], dtype=torch.long).to(device),
                }
                
                if image_path and self._tokenizer:
                    self._img_context_token_id = self._tokenizer.convert_tokens_to_ids(img_context_token)
            
            processed_data.append(processed_item)
        
        get_logger().info(f"Processed {len(processed_data)} samples for InternVL3.5")
        return processed_data
    
    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        get_logger().info("Initializing InternVL3.5 model with layer-wise loading...")

        global_torch_dtype = self.get_global_model_torch_dtype()

        origin_layers = self.config.llm_config.num_hidden_layers
        get_logger().info(f"Model with {origin_layers} text layers + {self.config.vision_config.num_hidden_layers} vision layers")

        self.config.llm_config.use_cache = False
        self.config.llm_config._attn_implementation = 'eager'

        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

        self.config.llm_config.num_hidden_layers = 1

        get_logger().info("Loading InternVL3.5 model...")
        try:
            model = AutoModel.from_pretrained(
                self.model_path,
                config=self.config,
                trust_remote_code=self.trust_remote_code,
                torch_dtype=global_torch_dtype,
                local_files_only=True,
                device_map="cpu",
            ).eval()
        except Exception as e:
            raise InvalidModelError(
                f"Failed to load InternVL3.5 model: {e}",
                action="Check model directory and trust_remote_code setting"
            ) from e

        self.config.llm_config.num_hidden_layers = origin_layers

        get_logger().info("Loading weights for vision encoder, first decoder layer, and lm_head...")
        state_dict = self._get_state_dict(model)
        state_dict = {k: v.to(global_torch_dtype) for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            get_logger().warning("Missing keys after load_state_dict: %s", missing)

        get_logger().info(f"Model initialized with {origin_layers} layers (1 loaded, others will be loaded on-demand)")

        return model
    
    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        get_logger().info("Processing vision encoder...")
        yield ProcessRequest(
            name="vision_model",
            module=model.vision_model,
            args=(),
            kwargs={}
        )
        
        get_logger().info("Processing text decoder layers...")
        yield from generated_decoder_layer_visit_func(
            model,
            transformer_blocks=self.generate_decoder_layer(model)
        )
    
    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        if isinstance(inputs, list):
            sample = inputs[0]
        else:
            sample = inputs
        
        pixel_values = sample.get('pixel_values')
        
        if pixel_values is not None:
            model_dtype = next(model.vision_model.parameters()).dtype
            pixel_values = pixel_values.to(dtype=model_dtype)
            vit_embeds = yield ProcessRequest(
                name="vision_model",
                module=model.vision_model,
                args=(pixel_values,),
                kwargs={'output_hidden_states': False, 'return_dict': True}
            )
            vit_embeds = vit_embeds['last_hidden_state'] if isinstance(vit_embeds, dict) else vit_embeds.last_hidden_state
        else:
            vit_embeds = yield ProcessRequest(
                name="vision_model",
                module=model.vision_model,
                args=(),
                kwargs={}
            )
            vit_embeds = None
        
        input_ids = sample['input_ids']
        attention_mask = sample['attention_mask']
        
        B, N = input_ids.shape
        input_embeds = model.language_model.get_input_embeddings()(input_ids)
        
        if vit_embeds is not None and self._img_context_token_id is not None:
            C = input_embeds.shape[-1]
            input_embeds = input_embeds.reshape(B * N, C)
            input_ids_flat = input_ids.reshape(B * N)
            selected = (input_ids_flat == self._img_context_token_id)
            num_img_tokens = selected.sum().item()
            
            vit_embeds = vit_embeds[:, 1:, :]
            h = w = int(vit_embeds.shape[1] ** 0.5)
            vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
            vit_embeds = model.pixel_shuffle(vit_embeds, scale_factor=model.downsample_ratio)
            vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
            vit_embeds = model.mlp1(vit_embeds)

            image_flags = sample.get('image_flags')
            if image_flags is not None:
                image_flags = image_flags.squeeze(-1)
                vit_embeds = vit_embeds[image_flags == 1]

            vit_embeds = vit_embeds.reshape(-1, C)
            vit_embeds = vit_embeds.to(device=input_embeds.device, dtype=input_embeds.dtype)

            if vit_embeds.shape[0] != num_img_tokens:
                get_logger().warning(
                    f"Vision-text fusion mismatch: vit_embeds count ({vit_embeds.shape[0]}) "
                    f"!= image_tokens ({num_img_tokens})"
                )
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds[:num_img_tokens]
            
            input_embeds = input_embeds.reshape(B, N, C)
        
        hidden_states = input_embeds

        cache_position = torch.arange(input_embeds.shape[1], device=input_embeds.device)
        position_ids = cache_position.unsqueeze(0).expand(input_embeds.shape[0], -1)
        position_embeddings = model.language_model.model.rotary_emb(input_embeds, position_ids)

        causal_mask = create_causal_mask(
            config=model.config.llm_config,
            input_embeds=input_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )
        
        for layer_idx, (name, layer) in enumerate(self.generate_decoder_layer(model)):
            layer_outputs = yield ProcessRequest(
                name=name,
                module=layer,
                args=(hidden_states,),
                kwargs={
                    'attention_mask': causal_mask,
                    'position_embeddings': position_embeddings,
                    'position_ids': position_ids,
                    'cache_position': cache_position,
                    'use_cache': False,
                }
            )
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs
    
    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        num_layers = self.config.llm_config.num_hidden_layers
        
        for layer_idx in range(num_layers):
            name = f"language_model.model.layers.{layer_idx}"
            layer = self._load_decoder_if_not_exist(model, name, layer_idx)
            yield name, layer
    
    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        try:
            decoder = model.get_submodule(name)
            try:
                _ = decoder.input_layernorm.weight.device
                return decoder
            except RuntimeError:
                pass
        except AttributeError:
            pass
        
        get_logger().info(f"Loading decoder layer {idx}...")
        
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
        
        with patch.object(nn.Linear, 'reset_parameters', lambda _self: None):
            get_logger().info(f'Creating decoder layer {idx} structure...')
            decoder = Qwen3DecoderLayer(
                self.config.llm_config,
                layer_idx=idx
            )
            
            state_dict = self._get_state_dict(decoder, prefix=name)
            decoder.load_state_dict(state_dict)
            decoder.eval()
            
            module_list: nn.ModuleList = model.language_model.model.layers
            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder
            
            get_logger().info(f'Decoder layer {idx} loaded successfully')
        
        return decoder
    
    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        model.config.llm_config.use_cache = need_kv_cache
        get_logger().info(f"KV cache {'enabled' if need_kv_cache else 'disabled'}")
    
    @property
    def num_image_token(self) -> int:
        image_size = self.config.force_image_size or self.config.vision_config.image_size
        patch_size = self.config.vision_config.patch_size
        downsample_ratio = self.config.downsample_ratio
        return int((image_size // patch_size) ** 2 * (downsample_ratio ** 2))
    
    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data['weight_map']
    
    def _get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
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
    
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config = []
        num_layers = self.config.llm_config.num_hidden_layers
        
        for layer_idx in range(num_layers):
            input_layernorm_mapping = MappingConfig(
                source=f"language_model.model.layers.{layer_idx}.input_layernorm",
                targets=[f"language_model.model.layers.{layer_idx}.self_attn.k_proj",
                         f"language_model.model.layers.{layer_idx}.self_attn.q_proj",
                         f"language_model.model.layers.{layer_idx}.self_attn.v_proj"]
            )
            
            post_layernorm_mapping = MappingConfig(
                source=f"language_model.model.layers.{layer_idx}.post_attention_layernorm",
                targets=[f"language_model.model.layers.{layer_idx}.mlp.gate_proj",
                         f"language_model.model.layers.{layer_idx}.mlp.up_proj"]
            )
            
            up_down_mapping = MappingConfig(
                source=f"language_model.model.layers.{layer_idx}.mlp.up_proj",
                targets=[f"language_model.model.layers.{layer_idx}.mlp.down_proj"]
            )
            
            adapter_config.extend([
                AdapterConfig(subgraph_type="norm-linear", mapping=input_layernorm_mapping),
                AdapterConfig(subgraph_type="norm-linear", mapping=post_layernorm_mapping),
                AdapterConfig(subgraph_type="up-down", mapping=up_down_mapping)
            ])
        
        return adapter_config
    
    def get_ln_fuse_map(self):
        ln_linear_map = {}
        num_layers = self.config.llm_config.num_hidden_layers
        
        for layer_idx in range(num_layers):
            ln_linear_map[f"language_model.model.layers.{layer_idx}.input_layernorm"] = [
                f"language_model.model.layers.{layer_idx}.self_attn.q_proj",
                f"language_model.model.layers.{layer_idx}.self_attn.k_proj",
                f"language_model.model.layers.{layer_idx}.self_attn.v_proj"
            ]
            ln_linear_map[f"language_model.model.layers.{layer_idx}.post_attention_layernorm"] = [
                f"language_model.model.layers.{layer_idx}.mlp.gate_proj",
                f"language_model.model.layers.{layer_idx}.mlp.up_proj"
            ]
        
        ln_linear_map["language_model.model.norm"] = ["language_model.lm_head"]
        
        return {}, ln_linear_map
    
    def get_bake_names(self):
        return [], []
    
    def get_rotate_map(self, block_size):
        config = self.config.llm_config
        hidden_size = config.hidden_size
        head_dim = getattr(config, 'head_dim', hidden_size // config.num_attention_heads)
        
        rot = QuaRotInterface.get_rotate_command(
            size=hidden_size,
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
            block_size=block_size,
        )
        rot_uv = QuaRotInterface.get_rotate_command(
            size=head_dim,
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
            block_size=block_size,
        )
        
        left_rot = {}
        right_rot = {}
        right_rot["language_model.model.embed_tokens"] = rot
        right_rot["language_model.lm_head"] = rot
        
        for layer_idx in range(config.num_hidden_layers):
            right_rot[f"language_model.model.layers.{layer_idx}.self_attn.q_proj"] = rot
            right_rot[f"language_model.model.layers.{layer_idx}.self_attn.k_proj"] = rot
            right_rot[f"language_model.model.layers.{layer_idx}.self_attn.v_proj"] = rot
            left_rot[f"language_model.model.layers.{layer_idx}.self_attn.o_proj"] = rot
            right_rot[f"language_model.model.layers.{layer_idx}.mlp.gate_proj"] = rot
            right_rot[f"language_model.model.layers.{layer_idx}.mlp.up_proj"] = rot
            left_rot[f"language_model.model.layers.{layer_idx}.mlp.down_proj"] = rot
        
        pre_run = QuaRotInterface.RotatePair(left_rot={}, right_rot={"language_model.model.embed_tokens": rot})
        rot_pairs = {'rot': QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)}
        
        left_rot_uv = {}
        right_rot_uv = {}
        for layer_idx in range(config.num_hidden_layers):
            left_rot_uv[f"language_model.model.layers.{layer_idx}.self_attn.v_proj"] = rot_uv
            right_rot_uv[f"language_model.model.layers.{layer_idx}.self_attn.o_proj"] = rot_uv
        rot_pairs['rot_uv'] = QuaRotInterface.RotatePair(left_rot=left_rot_uv, right_rot=right_rot_uv)
        
        return [pre_run], [pair for pair in rot_pairs.values()]