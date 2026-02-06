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
from typing import List, Any, Generator, Tuple, Dict, Optional
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniDecoderLayer
)
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from msmodelslim.core.const import DeviceType
from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    TransformersForwardBreak,
)
from msmodelslim.model.interface_hub import (
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    ModelSlimPipelineInterfaceV1,
    QuaRotInterface
)
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import get_valid_read_path, json_safe_load, MAX_READ_FILE_SIZE_32G


@logger_setter()
class Qwen25OmniThinkerModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    IterSmoothInterface,
    FlexSmoothQuantInterface):
    """
    Adapter for Qwen2.5-Omni model.
    Focuses on quantizing the 'thinker' (LLM) part for ASR scenarios.
    """

    def __init__(self, model_type: str, model_path: str, trust_remote_code: bool = False):
        self._processor = None
        self._tokenizer = None
        super().__init__(model_type, model_path, trust_remote_code)

    def get_model_pedigree(self) -> str:
        """Return model pedigree for best practice matching"""
        return 'qwen2_5_omni_thinker'
    
    def get_model_type(self) -> str:
        """Return model type"""
        return self.model_type

    def handle_dataset(
        self,
        dataset: Any,
        device: DeviceType = DeviceType.NPU
    ) -> List[Any]:
        """
        Prepare calibration dataset for Qwen2.5-Omni.
        """

        # 1. Init processor (once)
        self._processor = Qwen2_5OmniProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            local_files_only=True,
        )

        processed_data = []

        # 2. Preprocess each sample
        for item in tqdm(dataset, desc="Processing Qwen2.5-Omni calibration dataset"):

            # -------- normalize input sample --------
            text = item.text
            image_path = item.image
            audio_path = item.audio
            video_path = item.video
            # -------- build multimodal content --------
            if text and image_path is None and audio_path is None and video_path is None:
                content = text
            else:
                content = []
                content.append(
                    {"type": "text", "text": text}
                )
                if image_path:
                    image_path = get_valid_read_path(image_path)
                    content.append(
                        {"type": "image", "image": str(image_path)}
                    )
                if audio_path:
                    audio_path = get_valid_read_path(audio_path)
                    content.append(
                        {"type": "audio", "audio": str(audio_path)}
                    )
                if video_path:
                    video_path = get_valid_read_path(video_path)
                    content.append(
                        {"type": "video", "video": str(video_path)}
                    )

            conversation = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
                                "capable of perceiving auditory and visual inputs, as well as generating text "
                                "and speech."
                            )
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": content
                }
            ]

            # set use audio in video
            USE_AUDIO_IN_VIDEO = True

            # Preparation for batch inference
            text = self._processor.apply_chat_template(
                conversation, add_generation_prompt=True, tokenize=False
            )
            audios, images, videos = process_mm_info(
                conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO
            )
            inputs = self._processor(
                text=text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=USE_AUDIO_IN_VIDEO
            )
            
            processed_item = self._collect_inputs_to_device(
                inputs,
                device,
                keys=[
                    "input_ids",
                    "input_features",
                    "pixel_values",
                    "pixel_values_videos",
                    "image_grid_thw",
                    "video_grid_thw",
                    "attention_mask",
                    "feature_attention_mask",
                    "audio_feature_lengths",
                    "position_ids",
                    "past_key_values",
                    "inputs_embeds",
                    "rope_deltas",
                    "labels",
                    "use_cache",
                    "output_attentions",
                    "output_hidden_states",
                    "return_dict",
                    "use_audio_in_video",
                    "cache_position",
                    "video_second_per_grid",
                ],
                defaults={}
            )

            processed_data.append(processed_item)

        get_logger().info(
            f"Processed {len(processed_data)} Qwen2.5-Omni multimodal samples"
        )

        return processed_data

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        Initialize Qwen2.5-Omni.
        """
        try:
            from transformers import Qwen2_5OmniThinkerForConditionalGeneration
        except ImportError as e:
            raise ImportError(
                "Please install transformers with Qwen2.5-Omni support.",
                action="pip install transformers>=4.57.0"
            ) from e

        get_logger().info("Initializing Qwen2.5-Omni model...")

        thinker_config = self.config.thinker_config
        origin_layers = thinker_config.text_config.num_hidden_layers
        thinker_config.text_config.num_hidden_layers = 1
        self.config.use_cache = False 

        # 1. Load Skeleton
        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            self.model_path, config=thinker_config, trust_remote_code=self.trust_remote_code,
            torch_dtype="auto", local_files_only=True, device_map="cpu", 
            attn_implementation="eager", use_safetensors=True,
        ).eval()

        thinker_config.text_config.num_hidden_layers = origin_layers

        state_dict = self._get_state_dict(model, prefix='thinker')
        model.load_state_dict(state_dict)

        get_logger().info("Model initialized.")

        # Config fix
        model.config.num_attention_heads = thinker_config.text_config.num_attention_heads
        model.config.num_key_value_heads = thinker_config.text_config.num_key_value_heads

        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """
        Generate model visit pipeline for layer-wise processing.
        
        Uses the common layer-wise visit function for consistent behavior.
        
        Processing order:
            1. Visual encoder (model.visual) - processed as a whole
            2. Audio encoder (model.visual) - processed as a whole
            3. Text decoder layers (model.language_model.layers[0..N]) - loaded on-demand
        
        Yields:
            ProcessRequest(name, module, args, kwargs)
        """
        # 1. Audio Tower
        get_logger().info("Processing audio encoder...")
        yield ProcessRequest(
            name="audio_tower",
            module=model.audio_tower,
            args=(), kwargs={}
        )

        # 2. Visual Encoder (Includes Merger inside)
        get_logger().info("Processing vision encoder...")
        yield ProcessRequest(
            name="visual",
            module=model.visual,
            args=(), kwargs={}
        )

        # 3. Text Decoder
        get_logger().info("Processing text decoder layers...")
        yield from generated_decoder_layer_visit_func(
            model, 
            transformer_blocks=self.generate_decoder_layer(model)
        )

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """
        Generate model forward pipeline for calibration.

        Design goal:
        - Avoid re-implementing the original multimodal forward details (audio/vision fusion, RoPE, mask creation).
        - Reuse the *original* `Qwen2_5OmniThinkerForConditionalGeneration.forward()` to prepare the **real**
          inputs to the first decoder layer.
        - Only keep the minimal layer-wise scheduling loop needed by `LayerWiseRunner`:
          yield each decoder layer as a `ProcessRequest`, and propagate hidden_states between layers.

        Approach:
        - Register a `forward_pre_hook` on the first decoder layer (`model.model.layers[0]`).
        - Run one partial forward of the original model; when the hook is triggered, capture `(args, kwargs)`
          that are about to be passed into layer 0, then raise `TransformersForwardBreak` to stop execution.
        - Iterate decoder layers with the captured kwargs, and update hidden_states after each layer.

        Notes:
        - This keeps adapter development simple: for new models, developers mostly care about
          "do we have any special layer-to-layer operations?", rather than fully duplicating the upstream forward.
        - For models with mixed attention types (e.g. full vs sliding window), we rebuild the causal masks
          once from captured context and select the correct mask by `layer.attention_type`.
        
        Args:
            model: The Qwen2.5-Omni thinker model
            inputs: Preprocessed data from handle_dataset
        
        Yields:
            ProcessRequest with forward results
        """
        # 1) Extract one sample for calibration
        sample = inputs[0] if isinstance(inputs, list) else inputs

        # 2) Run a partial upstream forward to capture the real input of decoder layer 0
        first_block_input: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None

        def break_hook(_module: nn.Module, hook_args: Tuple[Any, ...], hook_kwargs: Dict[str, Any]):
            nonlocal first_block_input
            first_block_input = (hook_args, hook_kwargs)
            raise TransformersForwardBreak()

        # layer list is under model.model.layers (Qwen2_5OmniThinkerTextModel.layers)
        if not hasattr(model, "model") or not hasattr(model.model, "layers") or len(model.model.layers) == 0:
            raise InvalidModelError(
                "Qwen2.5-Omni thinker text layers not found on model.model.layers",
                action="Please check the model class and adapter init_model implementation",
            )

        hook_handle = model.model.layers[0].register_forward_pre_hook(
            break_hook, with_kwargs=True, prepend=True
        )

        try:
            if isinstance(sample, dict):
                model(**sample)
            else:
                model(sample)
        except TransformersForwardBreak:
            pass
        finally:
            hook_handle.remove()

        if first_block_input is None:
            raise InvalidModelError(
                "Cannot capture first decoder layer input via hook",
                action="Please check model forward and input tensors",
            )

        # 3) Build causal masks mapping (needed for mixed attention types)
        first_args, first_kwargs = first_block_input
        # hidden_states before layer0
        hidden_states = first_args[0]
        raw_attention_mask = sample.get("attention_mask") if isinstance(sample, dict) else None

        causal_mask_mapping: Optional[Dict[str, Any]] = None
        if isinstance(raw_attention_mask, dict):
            # already prepared by upstream (e.g. generate path)
            causal_mask_mapping = raw_attention_mask
        elif raw_attention_mask is not None:
            # rebuild once using captured context; mirror Qwen2_5OmniThinkerTextModel.forward behavior
            mask_kwargs = {
                "config": model.model.config,
                "input_embeds": hidden_states,
                "attention_mask": raw_attention_mask,
                "cache_position": first_kwargs.get("cache_position"),
                "past_key_values": first_kwargs.get("past_key_values"),
                # Note: decoder layers receive text_position_ids here (may be None)
                "position_ids": first_kwargs.get("position_ids"),
            }
            causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
            if getattr(model.model, "has_sliding_layers", False):
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        # 4) Iterate decoder layers in a layer-wise scheduling loop
        # Reuse the upstream-prepared kwargs; only update attention_mask per layer if mapping is available.
        common_kwargs = dict(first_kwargs)

        for _layer_idx, (name, layer) in enumerate(self.generate_decoder_layer(model)):
            if causal_mask_mapping is not None and hasattr(layer, "attention_type"):
                attn_type = getattr(layer, "attention_type")
                if isinstance(attn_type, str) and attn_type in causal_mask_mapping:
                    common_kwargs["attention_mask"] = causal_mask_mapping[attn_type]

            layer_outputs = yield ProcessRequest(
                name=name,
                module=layer,
                args=(hidden_states,),
                kwargs=common_kwargs,
            )
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs
        
    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        """
        Generate Qwen2.5-Omni thinker decoder layers on-demand.

        Decoder structure:
            thinker.model.layers[i]
        """

        text_config = self.config.thinker_config.text_config

        num_layers = text_config.num_hidden_layers

        for layer_idx in range(num_layers):
            layer_name = f"model.layers.{layer_idx}"

            # Load layer if not exists
            layer = self._load_decoder_if_not_exist(
                model=model,
                name=layer_name,
                idx=layer_idx,
            )

            yield layer_name, layer
    
    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """
        Enable/disable KV cache.
        
        For calibration, we typically don't need KV cache.
        """
        model.config.use_cache = need_kv_cache
        get_logger().info(f"KV cache {'enabled' if need_kv_cache else 'disabled'}")

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """
        Get adapter config for subgraph-based anti-outlier processing (iter_smooth).
        
        Defines the subgraph structure for norm-linear, ov, and other fusions.
        
        Includes both audio tower, vision encoder and text decoder layers.
        """
        adapter_config = []
        
        audio_config = self.config.thinker_config.audio_config
        vision_config = self.config.thinker_config.vision_config
        text_config = self.config.thinker_config.text_config

        for layer_idx in range(audio_config.num_hidden_layers):
            audio_attn_norm_linear_mapping_config = MappingConfig(
                source=f"audio_tower.layers.{layer_idx}.self_attn_layer_norm",
                targets=[
                    f"audio_tower.layers.{layer_idx}.self_attn.q_proj",
                    f"audio_tower.layers.{layer_idx}.self_attn.k_proj",
                    f"audio_tower.layers.{layer_idx}.self_attn.v_proj"
                ]
            )

            audio_attn_ov_mapping_config = MappingConfig(
                source=f"audio_tower.layers.{layer_idx}.self_attn.v_proj",
                targets=[f"audio_tower.layers.{layer_idx}.self_attn.out_proj"]
            )

            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=audio_attn_norm_linear_mapping_config
                ),
                AdapterConfig(
                    subgraph_type="ov",
                    mapping=audio_attn_ov_mapping_config,
                    extra_config={
                        'group_method': 'max'
                    }
                ),
            ])

        for layer_idx in range(vision_config.depth):
            # Norm-Linear: input_layernorm -> fused QKV
            visual_attn_norm_linear_mapping_config = MappingConfig(
                source=f"visual.blocks.{layer_idx}.norm1",
                targets=[
                    f"visual.blocks.{layer_idx}.attn.qkv"
                ]
            )

            # Note: OV mapping is not applicable with fused QKV
            # The qkv -> proj mapping would need special handling
            # For now, we skip the OV subgraph for visual attention

            visual_mlp_norm_linear_mapping_config = MappingConfig(
                source=f"visual.blocks.{layer_idx}.norm2",
                targets=[
                    f"visual.blocks.{layer_idx}.mlp.gate_proj",
                    f"visual.blocks.{layer_idx}.mlp.up_proj"
                ]
            )

            visual_mlp_up_down_mapping_config = MappingConfig(
                source=f"visual.blocks.{layer_idx}.mlp.up_proj",
                targets=[f"visual.blocks.{layer_idx}.mlp.down_proj"]
            )

            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=visual_attn_norm_linear_mapping_config
                ),
                # Skip OV mapping for fused QKV
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=visual_mlp_norm_linear_mapping_config
                ),
                AdapterConfig(
                    subgraph_type="up-down",
                    mapping=visual_mlp_up_down_mapping_config
                ),
            ])

        for layer_idx in range(text_config.num_hidden_layers):
            text_attn_norm_linear_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj"
                ]
            )
            
            # Note: OV mapping can cause accuracy degradation, so we skip it

            text_mlp_norm_linear_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.post_attention_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.mlp.gate_proj",
                    f"model.layers.{layer_idx}.mlp.up_proj"
                ]
            )

            text_mlp_up_down_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.mlp.up_proj",
                targets=[f"model.layers.{layer_idx}.mlp.down_proj"]
            )

            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=text_attn_norm_linear_mapping_config
                ),
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=text_mlp_norm_linear_mapping_config
                ),
                AdapterConfig(
                    subgraph_type="up-down",
                    mapping=text_mlp_up_down_mapping_config
                ),
            ])
        
        return adapter_config
    
    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        """Get weight map from model.safetensors.index.json"""
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data['weight_map']

    def _get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
        """
        Load state dict for a specific module from safetensors files.
        
        Args:
            module: The module to load weights for
            prefix: Name prefix for the module in the full model
        
        Returns:
            State dict for the module
        """
        weight_map = self._get_weight_map()
        
        # Get all parameter names for this module
        param_names = [name for name, _ in module.named_parameters()]
        
        # Group by safetensors file
        file_groups = defaultdict(list)
        for param_name in param_names:
            full_name = f"{prefix}.{param_name}" if prefix else param_name
            if full_name in weight_map:
                file_name = weight_map[full_name]
                file_groups[file_name].append(param_name)
        
        # Load weights file by file
        state_dict = {}
        for file_name, names in tqdm(file_groups.items(), desc=f"Loading {prefix}", leave=False):
            file_path = os.path.join(self.model_path, file_name)
            file_path = get_valid_read_path(file_path, extensions='safetensors', size_max=MAX_READ_FILE_SIZE_32G)
            
            with safe_open(file_path, framework='pt', device='cpu') as f:
                for param_name in names:
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    state_dict[param_name] = f.get_tensor(full_name)
        
        return state_dict

    def _load_decoder_if_not_exist(
        self,
        model: nn.Module,
        name: str,
        idx: int
    ) -> nn.Module:
        """
        Load a specific Qwen2.5-Omni decoder layer from safetensors if not already loaded.
        """

        # 1. 已存在且已 materialize → 直接返回
        try:
            decoder = model.get_submodule(name)
            try:
                _ = decoder.input_layernorm.weight.device
                get_logger().debug(f"Decoder layer {idx} already loaded")
                return decoder
            except RuntimeError:
                pass
        except AttributeError:
            pass

        get_logger().info(f"Loading Qwen2.5-Omni decoder layer {idx}...")

        # 2. 禁用 reset_parameters
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None):

            # 3. 正确创建 Decoder
            decoder = Qwen2_5OmniDecoderLayer(
                config=model.config.text_config,
                layer_idx=idx,
            )

            # 4. 使用 msmodelslim 既有的 state_dict 机制
            # 注意：prefix 必须是 Omni 的真实权重路径
            weight_prefix = f"thinker.model.layers.{idx}"

            state_dict = self._get_state_dict(
                decoder,
                prefix=weight_prefix
            )

            # 5. load_state_dict
            decoder.load_state_dict(state_dict, strict=True)
            decoder.eval()

            # 6. 注册回模型
            module_list: nn.ModuleList = model.model.layers

            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder

            get_logger().info(
                f"Decoder layer {idx} loaded successfully (Qwen2.5-Omni)"
            )

        return decoder