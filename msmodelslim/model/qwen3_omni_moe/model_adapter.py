# -*- coding: UTF-8 -*-
# pylint: disable=logging-fstring-interpolation,fixme,too-many-ancestors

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

import glob
import os
from collections import defaultdict
from functools import lru_cache
from typing import List, Any, Generator, Tuple, Dict
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from tqdm import tqdm

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    raise ImportError("Please install qwen_omni_utils by: pip install qwen_omni_utils")

from msmodelslim.core.const import DeviceType
from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.core.runner import (
    ForwardInvocation,
    TargetPlan,
    generated_forward_from,
)
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
)
from msmodelslim.model.interface_hub import (
    HeterogeneousScheduleOptionalInterface,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    ModelSlimPipelineInterfaceV1,
    AscendV1SaveInterface,
    OutputPropagateOptionalInterface,
)
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.utils.exception import InvalidDatasetError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import (
    get_valid_read_path,
    json_safe_load,
    json_safe_dump,
    MAX_READ_FILE_SIZE_32G,
)



@logger_setter()
class Qwen3OmniMoeThinkerModelAdapter(  # pylint: disable=too-many-ancestors
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    AscendV1SaveInterface,
    HeterogeneousScheduleOptionalInterface,
    OutputPropagateOptionalInterface,
):
    """
    Adapter for Qwen3-Omni-Moe model.
    Focuses on quantizing the 'thinker' (LLM) part for ASR scenarios.
    """

    def __init__(self, model_type: str, model_path: str, trust_remote_code: bool = False):
        self._processor = None
        self._tokenizer = None
        super().__init__(model_type, model_path, trust_remote_code)

    def allow_heterogeneous_schedule(self) -> bool:
        return True

    def get_target_phase_order(self):
        return ("audio_tower", "visual", "model.layers.*")

    def should_propagate_output(self, name: str) -> bool:
        # Towers must ReplaceOutput: native tower forward on the PausableForward
        # worker thread hangs on NPU for this MoE stack.
        _ = name
        return True

    def adapt_propagated_outputs(self, name: str, outputs):
        # ``visual`` returns ``(merged_tokens, deepstack_list)``. When a sample
        # has both image and video, transformers joins deepstacks with
        # ``expand_as`` masks and breaks (``[N,H]`` vs ``[N*H,H]``). Keep merged
        # tokens for embedding scatter; drop deepstack for calibration smoke.
        if name != "visual" and not name.endswith(".visual"):
            return outputs
        adapted = []
        for output in outputs:
            if isinstance(output, tuple) and output:
                adapted.append((output[0], []))
            else:
                adapted.append(output)
        return adapted

    def get_model_pedigree(self) -> str:
        """Return model pedigree for best practice matching"""
        return "qwen3_omni_moe"

    def get_model_type(self) -> str:
        """Return model type"""
        return self.model_type

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """
        Prepare calibration dataset for Qwen3-Omni-Moe.
        """
        from transformers import Qwen3OmniMoeProcessor

        # 1. Init processor (once)
        self._processor = Qwen3OmniMoeProcessor.from_pretrained(  # nosec B615: model_path is validated and local_files_only blocks Hub downloads.
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            local_files_only=True,
        )

        processed_data = []

        # 2. Preprocess each sample
        for line_id, item in enumerate(tqdm(dataset, desc="Processing Qwen3-Omni-Moe calibration dataset"), 1):
            # -------- normalize input sample --------
            text = item.text
            image_path = item.image
            audio_path = item.audio
            video_path = item.video
            # -------- build multimodal content --------

            if text is None and image_path is None and audio_path is None and video_path is None:
                get_logger().warning("Line %d: empty sample (no text/image/audio/video), skip.", line_id)
                continue
            if text and image_path is None and audio_path is None and video_path is None:
                content = text
            else:
                content = []
                if text:
                    content.append({"type": "text", "text": text})
                if image_path:
                    image_path = get_valid_read_path(image_path)
                    content.append({"type": "image", "image": str(image_path)})
                if audio_path:
                    audio_path = get_valid_read_path(audio_path)
                    content.append({"type": "audio", "audio": str(audio_path)})
                if video_path:
                    video_path = get_valid_read_path(video_path)
                    content.append({"type": "video", "video": str(video_path)})

            conversation = [{"role": "user", "content": content}]

            # set use audio in video
            USE_AUDIO_IN_VIDEO = True

            # Preparation for batch inference
            text = self._processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
            inputs = self._processor(
                text=text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=USE_AUDIO_IN_VIDEO,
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
                    "output_router_logits",
                    "use_audio_in_video",
                    "cache_position",
                    "video_second_per_grid",
                ],
                defaults={},
            )

            processed_data.append(processed_item)

        if len(processed_data) == 0:
            raise InvalidDatasetError(
                "No valid multimodal samples found in dataset for Qwen3-Omni. "
                "Qwen3-Omni currently requires four modalities (text, image, audio, video) for calibration."
            )

        get_logger().info(f"Processed {len(processed_data)} Qwen3-Omni-Moe multimodal samples")
        return processed_data

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        Initialize Qwen3-Omni-Moe.
        """
        try:
            from transformers import Qwen3OmniMoeThinkerForConditionalGeneration
        except ImportError as e:
            raise ImportError("Please install transformers with Qwen3-Omni-Moe support.") from e

        get_logger().info("Initializing Qwen3-Omni-Moe model...")

        thinker_config = self.config.thinker_config
        origin_layers = thinker_config.text_config.num_hidden_layers
        thinker_config.text_config.num_hidden_layers = 1
        self.config.use_cache = False

        # 1. Load Skeleton
        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)
        model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(  # nosec B615: model_path is validated and local_files_only blocks Hub downloads.
            self.model_path,
            config=thinker_config,
            trust_remote_code=self.trust_remote_code,
            torch_dtype="auto",
            local_files_only=True,
            device_map="cpu",
            attn_implementation="eager",
            use_safetensors=True,
        ).eval()

        thinker_config.text_config.num_hidden_layers = origin_layers

        state_dict = self._get_state_dict(model, prefix="thinker")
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
            1. Audio encoder (model.audio_tower) - processed as a whole
            2. Visual encoder (model.visual) - once for image and video
            3. Text decoder layers (model.layers[0..N]) - loaded on-demand

        Yields:
            ProcessRequest(name, module, args, kwargs)
        """
        get_logger().info("Processing audio encoder...")
        yield ProcessRequest(name="audio_tower", module=model.audio_tower, args=(), kwargs={})
        get_logger().info("Processing vision encoder...")
        yield ProcessRequest(name="visual", module=model.visual, args=(), kwargs={})

        get_logger().info("Processing text decoder layers...")
        yield from generated_decoder_layer_visit_func(model, transformer_blocks=self.generate_decoder_layer(model))


    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """Reuse native ``Thinker.forward`` via PausableForward (Adapter Bridge).

        Mask / RoPE / multimodal fusion stay inside transformers; we only pause at
        ``audio_tower``, ``visual``, and each text decoder layer.

        Init loads a 1-layer skeleton, so the decoder ``ModuleList`` is padded with
        ``meta`` placeholders before the native forward starts; each layer is
        materialised in place on pause (same pattern as Qwen3-VL).
        """
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeThinkerTextDecoderLayer,
        )

        sample = inputs[0] if isinstance(inputs, list) else inputs
        self._ensure_full_placeholder_layers(model)
        self._short_circuit_native_forward_tail(model)

        forward_kwargs = {
            key: sample[key]
            for key in (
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
                "output_router_logits",
                "use_audio_in_video",
                "cache_position",
                "video_second_per_grid",
            )
            if key in sample and sample[key] is not None
        }
        forward_kwargs["use_cache"] = False
        dtype = self.get_global_model_torch_dtype()
        for key, value in list(forward_kwargs.items()):
            if torch.is_tensor(value) and value.is_floating_point() and value.dtype != dtype:
                forward_kwargs[key] = value.to(dtype)

        # Pause at towers + text decoder layers. Towers use Continue (see
        # should_propagate_output) so native deepstack / scatter stay correct.
        return generated_forward_from(
            ForwardInvocation(
                module=model,
                forward_kwargs=forward_kwargs,
                on_pause=lambda capture: self._materialize_layer_on_pause(model, capture),
            ),
            TargetPlan(
                stage="process",
                pause_at=["audio_tower", "visual", Qwen3OmniMoeThinkerTextDecoderLayer],
                branch="multimodal",
                wait_timeout_s=120.0,
                join_timeout_s=120.0,
            ),
        )

    def _ensure_full_placeholder_layers(self, model: nn.Module) -> None:
        """Pad ``model.layers`` to full depth with ``meta`` placeholders."""
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeThinkerTextDecoderLayer,
        )

        module_list: nn.ModuleList = model.model.layers
        num_layers = self.config.thinker_config.text_config.num_hidden_layers
        if len(module_list) >= num_layers:
            return

        with patch.object(nn.Linear, "reset_parameters", lambda _self: None):
            for idx in range(len(module_list), num_layers):
                layer = Qwen3OmniMoeThinkerTextDecoderLayer(
                    config=model.config.text_config,
                    layer_idx=idx,
                )
                layer.eval()
                layer.to("meta")
                module_list.append(layer)
        get_logger().info("Prepared %d placeholder decoder layers (meta)", num_layers)

    def _materialize_layer_on_pause(self, model: nn.Module, capture: Any) -> None:
        """Load a paused decoder layer's weights in place (no-op for other blocks)."""
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeThinkerTextDecoderLayer,
        )

        module = capture.module
        if not isinstance(module, Qwen3OmniMoeThinkerTextDecoderLayer):
            return
        param = next(module.parameters(), None)
        if param is not None and param.device.type != "meta":
            return

        # Keep checkpoint dtypes (same as _load_decoder_if_not_exist).
        weight_prefix = f"thinker.{capture.block_name}"
        state_dict = self._get_state_dict(module, prefix=weight_prefix)
        module.load_state_dict(state_dict, assign=True)
        self._rematerialize_meta_buffers(module)
        module.eval()
        get_logger().info("Materialized %s weights in place", capture.block_name)

    @staticmethod
    def _rematerialize_meta_buffers(module: nn.Module) -> None:
        """Rebuild persistent=False buffers left on meta after ``load_state_dict(assign=True)``.

        Omni decoder layers keep rotary ``inv_freq`` off the checkpoint; without rematerializing
        it, ``LoadProcessor`` fails when moving the layer off ``meta``.
        """
        for child in module.modules():
            buf = child._buffers.get("inv_freq") if hasattr(child, "_buffers") else None
            if buf is None or buf.device.type != "meta":
                continue
            if hasattr(child, "rope_init_fn") and hasattr(child, "config"):
                inv_freq, attention_scaling = child.rope_init_fn(child.config, device="cpu")
                child.attention_scaling = attention_scaling
                child.register_buffer("inv_freq", inv_freq, persistent=False)
                if hasattr(child, "original_inv_freq"):
                    child.original_inv_freq = inv_freq
            else:
                child._buffers["inv_freq"] = torch.empty_like(buf, device="cpu")

    @staticmethod
    def _short_circuit_native_forward_tail(model: nn.Module) -> None:
        """No-op ``norm`` / fake ``lm_head`` so native forward can finish after layers.

        Layer-wise calibration has already processed every paused block; the Thinker
        still executes post-layer ``norm`` and ``lm_head`` which are not LoadProcessor'd
        and easily end up on the wrong device relative to ReplaceOutput activations.
        """
        if hasattr(model, "model") and hasattr(model.model, "norm"):
            def _identity_norm(hidden_states, *args, **kwargs):
                return hidden_states

            model.model.norm.forward = _identity_norm
            get_logger().info("Short-circuited model.norm for native forward tail")

        if hasattr(model, "lm_head"):
            vocab_size = None
            text_config = getattr(getattr(model, "config", None), "text_config", None)
            if text_config is not None:
                vocab_size = getattr(text_config, "vocab_size", None)
            if vocab_size is None:
                vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)

            def _zero_logits(hidden_states, *args, **kwargs):
                width = vocab_size if vocab_size is not None else hidden_states.shape[-1]
                return hidden_states.new_zeros(*hidden_states.shape[:-1], width)

            model.lm_head.forward = _zero_logits
            get_logger().info("Short-circuited lm_head for native forward tail")

    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        """
        Generate Qwen3-Omni-Moe thinker decoder layers on-demand.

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

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:  # TODO
        """
        Get adapter config for subgraph-based anti-outlier processing (iter_smooth).

        Defines the subgraph structure for norm-linear, ov, and other fusions.

        Includes both vision encoder and text decoder layers.
        """
        adapter_config = []

        audio_config = self.config.thinker_config.audio_config
        text_config = self.config.thinker_config.text_config

        for layer_idx in range(audio_config.num_hidden_layers):
            audio_attn_norm_linear_mapping_config = MappingConfig(
                source=f"audio_tower.layers.{layer_idx}.self_attn_layer_norm",
                targets=[
                    f"audio_tower.layers.{layer_idx}.self_attn.q_proj",
                    f"audio_tower.layers.{layer_idx}.self_attn.k_proj",
                    f"audio_tower.layers.{layer_idx}.self_attn.v_proj",
                ],
            )

            adapter_config.extend(
                [
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=audio_attn_norm_linear_mapping_config,
                    )
                ]
            )

        # Text decoder layers
        for layer_idx in range(text_config.num_hidden_layers):
            # Norm-Linear: input_layernorm -> QKV
            text_attn_norm_linear_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj",
                ],
            )
            # OV fusion: V -> O
            text_attn_ov_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.v_proj",
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"],
            )

            adapter_config.extend(
                [
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=text_attn_norm_linear_mapping_config,
                    ),
                    AdapterConfig(
                        subgraph_type="ov",
                        mapping=text_attn_ov_mapping_config,
                        extra_config={"group_method": "max"},
                    ),
                ]
            )

            if layer_idx not in text_config.mlp_only_layers:
                if (layer_idx + 1) % text_config.decoder_sparse_step != 0:
                    # Regular MLP layer
                    mlp_post_attention_layernorm_mapping_config = MappingConfig(
                        source=f"model.layers.{layer_idx}.post_attention_layernorm",
                        targets=[
                            f"model.layers.{layer_idx}.mlp.gate_proj",
                            f"model.layers.{layer_idx}.mlp.up_proj",
                        ],
                    )
                    mlp_up_down_mapping_config = MappingConfig(
                        source=f"model.layers.{layer_idx}.mlp.up_proj",
                        targets=[f"model.layers.{layer_idx}.mlp.down_proj"],
                    )
                    adapter_config.extend(
                        [
                            AdapterConfig(
                                subgraph_type="norm-linear",
                                mapping=mlp_post_attention_layernorm_mapping_config,
                            ),
                            AdapterConfig(
                                subgraph_type="up-down",
                                mapping=mlp_up_down_mapping_config,
                            ),
                        ]
                    )
                elif text_config.num_experts:
                    for expert_idx in range(text_config.num_experts):
                        moe_up_down_mapping_config = MappingConfig(
                            source=f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.up_proj",
                            targets=[f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.down_proj"],
                        )
                        adapter_config.extend(
                            [
                                AdapterConfig(
                                    subgraph_type="up-down",
                                    mapping=moe_up_down_mapping_config,
                                )
                            ]
                        )

        return adapter_config

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        """为满足 vLLM Ascend 要求，在描述/索引与权重文件中为键名统一添加 thinker. 前缀。"""
        prefix = "thinker."
        for name in (
            "quant_model_description.json",
            "quant_model_weights.safetensors.index.json",
        ):
            path = os.path.join(save_directory, name)
            data = json_safe_load(path)
            target = data.get("weight_map") if data.get("weight_map") is not None else data
            json_safe_dump({f"{prefix}{k}": v for k, v in target.items()}, path, indent=2)
        for path in glob.glob(os.path.join(save_directory, "*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as f:
                save_file({f"{prefix}{k}": f.get_tensor(k) for k in f.keys()}, path)

    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        """Get weight map from model.safetensors.index.json"""
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data["weight_map"]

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
            file_path = get_valid_read_path(file_path, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G)

            with safe_open(file_path, framework="pt", device="cpu") as f:
                for param_name in names:
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    state_dict[param_name] = f.get_tensor(full_name)

        return state_dict

    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        """
        Load a specific Qwen3-Omni-Moe decoder layer from safetensors if not already loaded.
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

        get_logger().info(f"Loading Qwen3-Omni-Moe decoder layer {idx}...")

        # 2. 禁用 reset_parameters
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None):
            from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
                Qwen3OmniMoeThinkerTextDecoderLayer,
            )

            # 3. 正确创建 Decoder
            decoder = Qwen3OmniMoeThinkerTextDecoderLayer(
                config=model.config.text_config,
                layer_idx=idx,
            )

            # 4. 使用 msmodelslim 既有的 state_dict 机制
            # 注意：prefix 必须是 Omni 的真实权重路径
            weight_prefix = f"thinker.model.layers.{idx}"

            state_dict = self._get_state_dict(decoder, prefix=weight_prefix)

            # 5. load_state_dict
            decoder.load_state_dict(state_dict, strict=True)
            decoder.eval()

            # 6. 注册回模型
            module_list: nn.ModuleList = model.model.layers

            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder

            get_logger().info(f"Decoder layer {idx} loaded successfully (Qwen3-Omni-Moe)")

        return decoder
