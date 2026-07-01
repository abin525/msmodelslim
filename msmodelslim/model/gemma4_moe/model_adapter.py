#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You may use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import gc
import glob
import os
import re
from collections import defaultdict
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
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func
from msmodelslim.model.interface_hub import (
    AscendV1SaveInterface,
    ModelSlimPipelineInterfaceV1,
)
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.utils.exception import InvalidModelError, UnsupportedError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import (
    get_valid_read_path,
    json_safe_dump,
    json_safe_load,
    MAX_READ_FILE_SIZE_512G,
)

from .moe_utils import UnstackedGemma4TextExperts

try:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
except ImportError:
    Gemma4TextExperts = None

# Float checkpoint uses fused 3D expert params; quant export uses split per-expert Linears.
_GEMMA4_FUSED_FLOAT_EXPERT_KEY_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\.experts\.(gate_up_proj|down_proj)$"
)


def _unwrap_forward_output(output: Any, field: str = "last_hidden_state") -> Any:
    """Normalize module forward outputs passed back through the generated runner."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        if field in output:
            value = output[field]
            return value if isinstance(value, torch.Tensor) else _unwrap_forward_output(value, field)
        return output
    if hasattr(output, field):
        return getattr(output, field)
    if isinstance(output, (list, tuple)) and output:
        return _unwrap_forward_output(output[0], field)
    return output


@logger_setter()
class Gemma4MoeModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    AscendV1SaveInterface,
):
    """
    Gemma4 VLM + MoE Model Adapter for msModelSlim.

    Supports Gemma4ForConditionalGeneration with enable_moe_block=True:
    - Vision encoder + MoE text decoder (dense MLP + routed experts per layer)
    - Mixed sliding/full attention layers
    - Bidirectional attention for vision tokens

    W8A8 dynamic quantization (per_token act + per_channel weight) is data-free and
    uses ``generate_model_visit`` only. Mixed/static W8A8 (per_tensor activation) requires
    ``handle_dataset`` + ``generate_model_forward`` for activation calibration.

    MoE 3D expert weights (``experts.gate_up_proj`` / ``experts.down_proj`` in float)
    are split into per-expert ``nn.Linear`` for W8A8 and saved as
    ``experts.{e}.gate_proj`` / ``up_proj`` / ``down_proj`` (no export refusion).
    """

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._processor = None
        super().__init__(model_type, model_path, trust_remote_code)

    def get_model_pedigree(self) -> str:
        """Return model pedigree for best practice matching."""
        return 'gemma4_moe'

    def get_model_type(self) -> str:
        """Return model type."""
        return self.model_type

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """
        Prepare multimodal calibration samples for static/mixed W8A8 (per_tensor activation).

        Supported sample structure: ``VlmCalibSample(text: str, image: Optional[str])``.

        Data-free dynamic W8A8 (``gemma4_moe_w8a8.yaml``) does not run forward; an empty
        dataset is acceptable. Mixed configs (``gemma4_moe_w8a8_mix.yaml``) require image+text.
        """
        if not dataset:
            get_logger().info(
                "No calibration dataset provided; forward-based quantization will not run.",
            )
            return []

        self._processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            local_files_only=True,
        )

        for item in dataset:
            is_dataclass = isinstance(item, VlmCalibSample)
            image_path = item.image if is_dataclass else item.get('image')
            text = item.text if is_dataclass else item.get('text')
            if image_path is None or text is None:
                raise UnsupportedError(
                    (
                        "Gemma4 MoE adapter requires both image and text "
                        "for calibration forward."
                    ),
                    action=(
                        "Please use multimodal (image+text) calibration data with "
                        "gemma4_moe_w8a8_mix.yaml or static W8A8; pure-text or "
                        "missing image is not supported yet."
                    ),
                )

        processed_data = []
        for item in tqdm(dataset, desc="Processing calibration dataset"):
            image_path = get_valid_read_path(
                item.image if isinstance(item, VlmCalibSample) else item.get('image')
            )
            text = item.text if isinstance(item, VlmCalibSample) else item.get('text')

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": text},
                    ],
                }
            ]
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )
            # Gemma4ForConditionalGeneration
            processed_item = self._collect_inputs_to_device(
                inputs,
                device,
                keys=[
                    'input_ids',
                    'pixel_values',
                    'pixel_values_videos',
                    'input_features',
                    'attention_mask',
                    'input_features_mask',
                    'position_ids',
                    'image_position_ids',
                    'video_position_ids',
                    'past_key_values',
                    'mm_token_type_ids',
                    'inputs_embeds',
                    'labels',
                    'use_cache',
                    'logits_to_keep',
                ],
                defaults={'logits_to_keep': 0, 'use_cache': False},
            )
            processed_data.append(processed_item)

        get_logger().info(f"Processed {len(processed_data)} multimodal Gemma4 MoE samples")
        return processed_data

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        Initialize model with vision encoder on CPU and text decoder with only 1 layer.

        Strategy:
            - Save original layer count
            - Temporarily set num_hidden_layers to 1
            - Load model with vision encoder + 1 text decoder layer
            - Restore original layer count
            - Other layers will be loaded on-demand in generate_decoder_layer
        """
        try:
            from transformers import Gemma4ForConditionalGeneration
        except ImportError as e:
            raise InvalidModelError(
                "Failed to import Gemma4ForConditionalGeneration. "
                "Please install transformers with Gemma4 support (>=5.5.0).",
                action="pip install transformers>=5.5.0",
            ) from e

        text_config = self.config.text_config
        if not getattr(text_config, 'enable_moe_block', False):
            raise UnsupportedError(
                "Gemma4MoeModelAdapter is for MoE models (enable_moe_block=True). "
                "For dense checkpoints (e.g. gemma-4-31B-it), use --model_type gemma4.",
                action="Use gemma4 adapter in config.ini for dense variants.",
            )

        get_logger().info("Initializing Gemma4 MoE model with v1 framework (layer-wise loading)...")

        origin_layers = text_config.num_hidden_layers
        get_logger().info(f"Model with {origin_layers} MoE text layers + vision encoder")

        text_config.num_hidden_layers = 1
        self.config.use_cache = False

        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

        get_logger().info("Loading vision encoder and first text decoder layer...")
        model = Gemma4ForConditionalGeneration.from_pretrained(
            self.model_path,
            config=self.config,
            trust_remote_code=self.trust_remote_code,
            torch_dtype="auto",
            local_files_only=True,
            device_map="cpu",
            attn_implementation='eager',
        ).eval()

        text_config.num_hidden_layers = origin_layers

        self.config._attn_implementation = 'eager'
        text_config._attn_implementation = 'eager'

        get_logger().info("Loading weights for vision encoder, first decoder layer, and lm_head...")
        state_dict = self._get_state_dict(model)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            get_logger().warning(
                "load_state_dict with strict=False: missing key(s) in state_dict: %s",
                missing,
            )
        if unexpected:
            get_logger().warning(
                "load_state_dict with strict=False: unexpected key(s) in state_dict: %s",
                unexpected,
            )

        if hasattr(model.config.text_config, 'num_attention_heads'):
            model.config.num_attention_heads = model.config.text_config.num_attention_heads
            get_logger().info(f"Set model.config.num_attention_heads = {model.config.num_attention_heads}")
        if hasattr(model.config.text_config, 'num_key_value_heads'):
            model.config.num_key_value_heads = model.config.text_config.num_key_value_heads
            get_logger().info(f"Set model.config.num_key_value_heads = {model.config.num_key_value_heads}")

        get_logger().info(
            f"Model initialized with {origin_layers} layers (1 loaded, others will be loaded on-demand)"
        )

        if text_config.enable_moe_block and len(model.model.language_model.layers) > 0:
            get_logger().info("Layer 0: converting MoE experts to nn.Linear...")
            self._convert_moe_experts(model.model.language_model.layers[0], 0)
            get_logger().info("Layer 0: MoE experts conversion completed")

        return model


    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """
        Generate model visit pipeline for layer-wise processing.

        Processing order:
            1. Vision encoder (model.vision_tower)
            2. Vision projection (model.embed_vision)
            3. Text decoder layers (model.language_model.layers[0..N])
        """
        get_logger().info("Processing vision encoder...")
        if model.model.vision_tower is not None:
            yield ProcessRequest(
                name="model.vision_tower",
                module=model.model.vision_tower,
                args=(),
                kwargs={},
            )

        get_logger().info("Processing vision projection...")
        if model.model.embed_vision is not None:
            yield ProcessRequest(
                name="model.embed_vision",
                module=model.model.embed_vision,
                args=(),
                kwargs={},
            )

        get_logger().info("Processing text decoder layers...")
        yield from generated_decoder_layer_visit_func(
            model,
            transformer_blocks=self.generate_decoder_layer(model),
        )

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """
        Generate model forward pipeline for static/mixed W8A8 activation calibration.

        Processing order mirrors ``Gemma4Model.forward``:
            1. Vision encoder (model.vision_tower)
            2. Vision projection (model.embed_vision)
            3. Merge image features into text embeddings
            4. Text decoder layers (model.language_model.layers[0..N])
        """
        from transformers import Gemma4ForConditionalGeneration
        from transformers.models.gemma4.modeling_gemma4 import create_causal_mask_mapping

        if isinstance(inputs, list):
            sample = inputs[0]
        else:
            sample = inputs

        device = next(model.parameters()).device
        text_config = self.config.text_config
        pixel_values = sample.get('pixel_values')
        if pixel_values is not None:
            pixel_values = pixel_values.to(device)
        pixel_position_ids = sample.get('pixel_position_ids')
        if pixel_position_ids is None:
            pixel_position_ids = sample.get('image_position_ids')
        if pixel_position_ids is not None:
            pixel_position_ids = pixel_position_ids.to(device)
        input_ids = sample['input_ids'].to(device)
        attention_mask = sample.get('attention_mask')
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        mm_token_type_ids = sample.get('mm_token_type_ids')
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids.to(device)

        if pixel_values is not None and pixel_position_ids is None:
            raise UnsupportedError(
                "Calibration sample is missing image position ids required by Gemma4 vision encoder.",
                action="Ensure handle_dataset collects image_position_ids from Gemma4Processor output.",
            )

        image_features = None
        if pixel_values is not None and model.model.vision_tower is not None:
            vision_outputs = yield ProcessRequest(
                name="model.vision_tower",
                module=model.model.vision_tower,
                args=(pixel_values,),
                kwargs={'pixel_position_ids': pixel_position_ids},
            )
            if model.model.embed_vision is not None:
                vision_hidden = _unwrap_forward_output(vision_outputs, "last_hidden_state")
                image_features = yield ProcessRequest(
                    name="model.embed_vision",
                    module=model.model.embed_vision,
                    args=(vision_hidden,),
                    kwargs={},
                )
                image_features = _unwrap_forward_output(image_features)

        image_mask, video_mask, audio_mask = model.model.get_placeholder_mask(input_ids=input_ids)
        multimodal_mask = image_mask | video_mask | audio_mask

        llm_input_ids = input_ids.clone()
        llm_input_ids[multimodal_mask] = text_config.pad_token_id
        inputs_embeds = model.model.language_model.embed_tokens(llm_input_ids)

        per_layer_inputs = None
        if image_features is not None:
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask_expanded = image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(
                image_mask_expanded,
                image_features.to(inputs_embeds.device),
            )

        position_ids = sample.get('position_ids')
        if position_ids is not None:
            position_ids = position_ids.to(device)
            if position_ids.ndim == 3:
                position_ids = position_ids[0]
        else:
            position_ids = torch.arange(
                inputs_embeds.shape[1], device=device
            ).unsqueeze(0)

        if getattr(text_config, 'use_bidirectional_attention', None) == 'vision':
            causal_mask_mapping = create_causal_mask_mapping(
                self.config,
                inputs_embeds,
                attention_mask,
                past_key_values,
                position_ids,
                mm_token_type_ids,
                pixel_values,
                is_training=False,
            )
        else:
            causal_mask_mapping = Gemma4ForConditionalGeneration.create_masks_for_generate(
                self.config,
                inputs_embeds,
                attention_mask,
                past_key_values,
                position_ids,
                mm_token_type_ids,
            )

        language_model = model.model.language_model
        position_embeddings = {
            layer_type: language_model.rotary_emb(inputs_embeds, position_ids, layer_type)
            for layer_type in language_model.unique_layer_types
        }

        hidden_states = inputs_embeds
        shared_kv_states: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_idx, (name, layer) in enumerate(self.generate_decoder_layer(model)):
            layer_type = text_config.layer_types[layer_idx]
            per_layer_input = None
            hidden_states = yield ProcessRequest(
                name=name,
                module=layer,
                args=(hidden_states,),
                kwargs={
                    'per_layer_input': per_layer_input,
                    'shared_kv_states': shared_kv_states,
                    'attention_mask': causal_mask_mapping[layer_type],
                    'position_ids': position_ids,
                    'position_embeddings': position_embeddings[layer_type],
                    'past_key_values': past_key_values,
                },
            )
            hidden_states = _unwrap_forward_output(hidden_states)

    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        """Generate decoder layers, loading them on-demand."""
        num_layers = self.config.text_config.num_hidden_layers

        for layer_idx in range(num_layers):
            name = f"model.language_model.layers.{layer_idx}"
            layer = self._load_decoder_if_not_exist(model, name, layer_idx)
            yield name, layer

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """Enable/disable KV cache."""
        model.config.use_cache = need_kv_cache
        get_logger().info(f"KV cache {'enabled' if need_kv_cache else 'disabled'}")

    def _copy_missing_float_tensors(
        self,
        items: dict[str, Any],
        *,
        stack_tensors: bool,
    ) -> dict[str, Any]:
        """Copy float-only tensors (e.g. layer_scalar) from the source checkpoint."""
        float_weight_map = self._get_weight_map()
        missing_keys = [
            key
            for key in float_weight_map
            if key not in items
            and not _GEMMA4_FUSED_FLOAT_EXPERT_KEY_RE.match(key)
        ]
        if not missing_keys:
            return items

        copied = dict(items)
        if stack_tensors:
            file_groups: dict[str, list[str]] = defaultdict(list)
            for key in missing_keys:
                file_groups[float_weight_map[key]].append(key)
            for file_name, keys in file_groups.items():
                file_path = os.path.join(self.model_path, file_name)
                file_path = get_valid_read_path(
                    file_path, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_512G
                )
                with safe_open(file_path, framework="pt", device="cpu") as f:
                    for key in keys:
                        copied[key] = f.get_tensor(key)
        else:
            for key in missing_keys:
                copied[key] = "FLOAT"
        return copied

    @classmethod
    def _rewrite_sharded_quant_weights(
        cls,
        save_directory: str,
        tensors: dict[str, torch.Tensor],
        *,
        part_file_size_gb: int = 4,
    ) -> None:
        from msmodelslim.core.quant_service.modelslim_v1.save.utils.safetensors import (
            BufferedSafetensorsWriter,
        )

        for path in glob.glob(os.path.join(save_directory, "quant_model_weights*.safetensors")):
            os.remove(path)

        writer = BufferedSafetensorsWriter(
            logger=get_logger(),
            max_gb_size=part_file_size_gb,
            save_directory=save_directory,
            save_prefix="quant_model_weights",
        )
        for key, tensor in sorted(tensors.items()):
            writer.write(key, tensor)
        writer.close()

        index_path = os.path.join(save_directory, "quant_model_weights.safetensors.index.json")
        if os.path.isfile(index_path):
            index_data = json_safe_load(index_path)
            index_data.setdefault("metadata", {})["total_size"] = sum(
                tensor.numel() * tensor.element_size() for tensor in tensors.values()
            )
            json_safe_dump(index_data, index_path, indent=2)

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        """
        Merge missing float tensors from the source checkpoint into quant export artifacts.

        MoE experts stay in split layout (``experts.{e}.gate_proj`` etc.) as written
        by the saver. Quantized visit skips vision tower / embed_vision (YAML exclude)
        and never quantizes buffers such as ``layer_scalar``; those are copied here.
        """
        desc_path = os.path.join(save_directory, "quant_model_description.json")
        if os.path.isfile(desc_path):
            desc = json_safe_load(desc_path)
            desc = self._copy_missing_float_tensors(desc, stack_tensors=False)
            json_safe_dump(desc, desc_path, indent=2)

        all_tensors: dict[str, torch.Tensor] = {}
        for path in glob.glob(os.path.join(save_directory, "quant_model_weights*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    all_tensors[key] = f.get_tensor(key)

        if all_tensors:
            all_tensors = self._copy_missing_float_tensors(all_tensors, stack_tensors=True)
            self._rewrite_sharded_quant_weights(save_directory, all_tensors)

        get_logger().info(
            "Gemma4 MoE export: merged missing float tensors in %s",
            save_directory,
        )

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
            file_path = get_valid_read_path(file_path, extensions='safetensors', size_max=MAX_READ_FILE_SIZE_512G)

            with safe_open(file_path, framework='pt', device='cpu') as f:
                for param_name in names:
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    state_dict[param_name] = f.get_tensor(full_name)

        return state_dict

    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        """Load a specific MoE decoder layer from safetensors if not already loaded."""
        text_config = self.config.text_config
        try:
            decoder = model.get_submodule(name)
            try:
                _ = decoder.input_layernorm.weight.device
                get_logger().debug(f"Layer {idx} already loaded")
                if text_config.enable_moe_block:
                    self._convert_moe_experts(decoder, idx)
                return decoder
            except RuntimeError:
                pass
        except AttributeError:
            pass

        get_logger().info(f"Loading decoder layer {idx}...")

        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer

        with patch.object(nn.Linear, 'reset_parameters', lambda _self: None):
            get_logger().info(f'Creating decoder layer {idx} structure...')
            decoder = Gemma4TextDecoderLayer(
                text_config,
                layer_idx=idx,
            )

            state_dict = self._get_state_dict(decoder, prefix=name)
            decoder.load_state_dict(state_dict, strict=False)
            decoder.eval()

            module_list: nn.ModuleList = model.model.language_model.layers
            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder

            get_logger().info(f'Decoder layer {idx} loaded successfully')

        if text_config.enable_moe_block:
            self._convert_moe_experts(decoder, idx)

        return decoder

    def _convert_moe_experts(self, layer: nn.Module, layer_idx: int) -> None:
        """
        Split float 3D ``Gemma4TextExperts`` into per-expert ``nn.Linear`` for W8A8.

        Export keys (same as visit):
            ...experts.{e}.gate_proj.weight / .weight_scale
            ...experts.{e}.up_proj.weight / .weight_scale
            ...experts.{e}.down_proj.weight / .weight_scale
        """
        if Gemma4TextExperts is None:
            get_logger().warning("Gemma4TextExperts not available, skipping MoE conversion")
            return

        original_experts = layer.experts
        if isinstance(original_experts, UnstackedGemma4TextExperts):
            return
        if not isinstance(original_experts, Gemma4TextExperts):
            get_logger().warning(
                f"Layer {layer_idx} experts is not Gemma4TextExperts, skipping conversion. "
                f"Got: {type(original_experts)}"
            )
            return

        get_logger().info(f"Layer {layer_idx}: converting MoE experts to nn.Linear...")
        unstacked_experts = UnstackedGemma4TextExperts(
            self.config.text_config,
            original_experts,
            copy_weights=False,
        )
        unstacked_experts._transform_weights_from_original(original_experts, in_place=True)
        unstacked_experts.eval()
        layer.experts = unstacked_experts
        del original_experts
        gc.collect()
        get_logger().info(f"Layer {layer_idx}: MoE experts conversion completed")

