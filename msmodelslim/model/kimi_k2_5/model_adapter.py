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
from functools import lru_cache
from pathlib import Path
from typing import List, Any, Generator, Tuple, Dict
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoProcessor
# from transformers.masking_utils import create_causal_mask
# from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer

from msmodelslim.core.const import DeviceType
from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.graph import AdapterConfig, MappingConfig, FusionConfig
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
)
from msmodelslim.model.interface_hub import (
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    ModelSlimPipelineInterfaceV1,
)
from msmodelslim.processor.quarot import QuaRotInterface
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.infra.vlm_dataset_loader import VlmCalibSample
from msmodelslim.utils.exception import InvalidModelError, UnsupportedError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import (
    get_valid_read_path,
    json_safe_load,
    MAX_READ_FILE_SIZE_32G,
)

from msmodelslim.model.kimi_k2_5.modeling_kimi_k25 import KimiK25ForConditionalGeneration
from msmodelslim.model.kimi_k2_5.modeling_deepseek import DeepseekV3DecoderLayer

from msmodelslim.model.kimi_k2_5.kimi_k25_processor import KimiK25Processor  # 确保路径正确
from msmodelslim.model.kimi_k2_5.kimi_k25_vision_processing import KimiK25VisionProcessor
from msmodelslim.model.kimi_k2_5.tokenization_kimi import TikTokenTokenizer           # 替换为实际 tokenizer 路径

# from .convert_fp8_to_bf16 import auto_convert_module_fp8_to_bf16

from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask

from msmodelslim.utils.security.model import SafeGenerator
from contextlib import contextmanager
import traceback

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
class KimiK25ModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    QuaRotInterface,
):

    def __init__(
        self, model_type: str, model_path: Path, trust_remote_code: bool = False
    ):
        # Cache for processor (used in dataset handling)
        self._processor = None
        self._tokenizer = None
        super().__init__(model_type, model_path, trust_remote_code)

    def get_model_pedigree(self) -> str:
        """Return model pedigree for best practice matching"""
        return "kimi_k2_5"

    def get_model_type(self) -> str:
        """Return model type"""
        return self.model_type


# ============================== 需要修改 ============================
    def handle_dataset(
        self, dataset: Any, device: DeviceType = DeviceType.NPU
    ) -> List[Any]:
        """
        Handle multimodal Kimi2.5 calibration dataset.

        Supported sample structure:
            VlmCalibSample(text: str, image: str)  # image must be non-None

        For image+text samples, messages are constructed as:
            [{"role": "user", "content": [
                {"type": "image_url", "image_url": "<path>"},
                {"type": "text", "text": text}
            ]}]

        Returns a list of processor-ready dicts for LayerWiseRunner.
        """

        # Load processor using custom classes
        self._processor = KimiK25Processor(
            image_processor=KimiK25VisionProcessor.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
                local_files_only=True,
            ),
            tokenizer=TikTokenTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
                local_files_only=True,
            ),
            # chat_template 可选：若模型卡中未提供，需手动传入
        )

        # Validate modality: Kimi2.5 requires both image and text
        for item in dataset:
            if item.image is None or item.text is None:
                raise UnsupportedError(
                    "Kimi2.5 adapter requires both image and text for calibration.",
                    action="Use multimodal (image+text) data only."
                )

        processed_data = []
        for item in tqdm(dataset, desc="Processing Kimi2.5 calibration dataset"):
            # Construct messages in Kimi2.5 expected format
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": get_valid_read_path(item.image)},
                    {"type": "text", "text": item.text}
                ]
            }]

            # End-to-end processing: tokenize + vision encoding
            inputs = self._processor(
                messages=messages,
                return_tensors="pt"
            )  # Returns BatchFeature
            

            # Collect required tensors and move to device
            processed_item = self._collect_inputs_to_device(
                inputs,
                device,
                keys=[
                    "input_ids",
                    "pixel_values",
                    "grid_thws",  # Kimi2.5 uses 'grid_thws' (plural)
                    "attention_mask",
                ],
                defaults={}
            )
            processed_data.append(processed_item)

        get_logger().info(f"processed_data >>>")
        get_logger().info(processed_data)
        get_logger().info(f"Processed {len(processed_data)} Kimi2.5 multimodal samples")
        return processed_data


# ============== 已修改，加载模型需要修改 ===============
    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        Initialize model with vision encoder on CPU and text decoder with only 1 layer.

        Strategy (similar to DeepSeek-V3):
            - Save original layer count
            - Temporarily set num_hidden_layers to 1
            - Load model with vision encoder + 1 text decoder layer
            - Restore original layer count
            - Other layers will be loaded on-demand in generate_decoder_layer

        Returns:
            Model with vision encoder + 1 decoder layer loaded, others on meta
        """

        # Save original layer count
        with default_dtype(torch.bfloat16):
            origin_layers = self.config.text_config.num_hidden_layers
            get_logger().info(
                f"Model with {origin_layers} text layers + {self.config.vision_config.vt_num_hidden_layers} vision layers"
            )
            # Temporarily set to 1 layer for initialization
            self.config.text_config.num_hidden_layers = 1
            self.config.use_cache = False  # Disable cache to save memory

            # Validate model path
            self.model_path = get_valid_read_path(
                str(self.model_path), is_dir=True, check_user_stat=True
            )


            # Load model with only 1 text decoder layer
            # Vision encoder is fully loaded, text decoder has only 1 layer
            get_logger().info("Loading vision encoder and first text decoder layer...")

            self.config._attn_implementation = "eager"
            self.config.text_config._attn_implementation = "eager"
            self.config.vision_config._attn_implementation = "eager"
            # --------------------------------这里需要改写纯模型------------------------------
            # model = KimiK25ForConditionalGeneration.from_pretrained(
            #     self.model_path,
            #     config=self.config,
            #     trust_remote_code=self.trust_remote_code,
            #     torch_dtype="auto",
            #     local_files_only=True,
            #     device_map="cpu",  # All on CPU for now
            #     attn_implementation="eager",  # Required: prevents KeyError when accessing ALL_ATTENTION_FUNCTIONS
            # ).eval()
            model = SafeGenerator.get_model_from_pretrained(model_path=str(self.model_path),
                                                                config=self.config,
                                                                trust_remote_code=self.trust_remote_code,
                                                                device_map="cpu",
                                                                torch_dtype="auto",
                                                                low_cpu_mem_usage=False,
                                                                attn_implementation='eager')
            # --------------------------------------------------------------------

            # Restore original layer count
            self.config.text_config.num_hidden_layers = origin_layers

            # Ensure _attn_implementation is set for dynamically loaded layers
            # This prevents KeyError when layers access ALL_ATTENTION_FUNCTIONS[config._attn_implementation]
            self.config.text_config._attn_implementation = "eager"
            self.config.vision_config._attn_implementation = "eager"

            # Load full state_dict for the first layer + vision encoder + lm_head
            get_logger().info(
                "Loading weights for vision encoder, first decoder layer, and lm_head..."
            )
            state_dict = self._get_state_dict(model)
            model.load_state_dict(state_dict)

            # auto_convert_module_fp8_to_bf16("", model, str(self.model_path))
            model.eval()
            # CRITICAL: Copy text_config attention heads to model.config for OV smoothing
            # BaseSmoothProcessor._apply_standard_ov_smooth() reads from model.config, not model.config.text_config
            # This must be done AFTER model is loaded
            if hasattr(model.config.text_config, "num_attention_heads"):
                model.config.num_attention_heads = (
                    model.config.text_config.num_attention_heads
                )
                get_logger().info(
                    f"Set model.config.num_attention_heads = {model.config.num_attention_heads}"
                )
            if hasattr(model.config.text_config, "num_key_value_heads"):
                model.config.num_key_value_heads = (
                    model.config.text_config.num_key_value_heads
                )
                get_logger().info(
                    f"Set model.config.num_key_value_heads = {model.config.num_key_value_heads}"
                )

            get_logger().info(
                f"Model initialized with {origin_layers} layers (1 loaded, others will be loaded on-demand)"
            )

            return model


# ============== 已修改==============
    def generate_model_visit(
        self, model: nn.Module
    ) -> Generator[ProcessRequest, Any, None]:
        """
        Generate model visit pipeline for layer-wise processing.

        Uses the common layer-wise visit function for consistent behavior.

        Processing order:
            1. Vision encoder (model.visual) - processed as a whole
            2. Text decoder layers (model.language_model.layers[0..N]) - loaded on-demand

        Yields:
            ProcessRequest(name, module, args, kwargs)
        """
        # 1. Process vision encoder first
        get_logger().info("Processing vision encoder...")
        yield ProcessRequest(
            name="vision_tower", module=model.vision_tower, args=(), kwargs={}
        )

        get_logger().info("Processing mm_projector encoder...")
        yield ProcessRequest(
            name="mm_projector", module=model.mm_projector, args=(), kwargs={}
        )

        # 2. Process text decoder layers one by one using standard visit function
        get_logger().info("Processing text decoder layers...")
        yield from generated_decoder_layer_visit_func(
            model, transformer_blocks=self.generate_decoder_layer(model)
        )
# =================================
    
    def log_model_device_info(self, model, prefix="model"):
        """Log device info for all model parameters and buffers"""
        device_info = {}
        
        # Check parameters
        for name, param in model.named_parameters():
            device = str(param.device)
            device_info.setdefault(device, []).append(f"param:{name}")
        
        # Check buffers (like running_mean in BatchNorm)
        for name, buffer in model.named_buffers():
            device = str(buffer.device)
            device_info.setdefault(device, []).append(f"buffer:{name}")
        
        get_logger().info(f"{prefix} device distribution:")
        for device, items in device_info.items():
            get_logger().info(f"  {device}: {len(items)} tensors")


    def log_tensor_devices(self, name: str, tensor):
        """Log device of a tensor or list of tensors"""
        if tensor is None:
            get_logger().info(f"{name}: None")
        elif isinstance(tensor, torch.Tensor):
            get_logger().info(f"{name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device}")
        elif isinstance(tensor, (list, tuple)) and len(tensor) > 0:
            if isinstance(tensor[0], torch.Tensor):
                get_logger().info(f"{name}: list of {len(tensor)} tensors, first: shape={tensor[0].shape}, dtype={tensor[0].dtype}, device={tensor[0].device}")
            else:
                get_logger().info(f"{name}: list with non-tensor elements")
        else:
            get_logger().info(f"{name}: type={type(tensor)}")

# 1.handle daraset中的default是什么

#  ---------- 需修改，周一完成修改 ------------
    def generate_model_forward(
        self, model: nn.Module, inputs: Any
    ) -> Generator[ProcessRequest, Any, None]:
        """
        Generate forward pipeline for Kimi2.5 (Llava-style) multimodal model calibration.

        This function replicates the exact fusion logic in Kimi2.5's forward:
        - Extract image features via vision_tower
        - Project via mm_projector (if exists)
        - Merge into text embeddings using _merge_input_ids_with_image_features
        - Run language model layers with correct attention_mask & position_ids

        Assumptions for calibration:
        - No labels (labels=None)
        - No past_key_values (prefill-only)
        - Input is a single sample or first of batch

        Args:
            model: Full Kimi2.5 model (with vision_tower, mm_projector, language_model)
            inputs: Dict containing "input_ids", "pixel_values", "grid_thws", "attention_mask"

        Yields:
            ProcessRequest for vision_tower, mm_projector, and each decoder layer.
        """
        get_logger().info("=== generate_model_forward 被调用 ===")
        get_logger().info("调用栈:\n")
        get_logger().info(traceback.format_stack())
        # For multimodal models, forward is more complex
        # We need to handle the vision-language fusion

        # get_logger().info("=" * 50)
        # self.log_model_device_info(model, "Kimi2.5")
        # get_logger().info("=" * 50)
        # 1. Extract first sample for calibration
        # 1. 提取校准样本
        if isinstance(inputs, list):
            sample = inputs[0]
        else:
            sample = inputs

        # ========== 阶段1: 视觉编码器完整前向传播 ==========
        # 根据inputs中不为None的字段，明确视觉部分的输入参数
        # 具体的实现逻辑，请参考原模型定义
        # 2. Vision encoder forward
        input_ids = sample["input_ids"]
        attention_mask = sample.get("attention_mask", None)
        pixel_values = sample.get("pixel_values", None)
        grid_thws = sample.get("grid_thws", None)

        get_logger().info(f"model >>>")
        get_logger().info(model)
        # get_logger().info(f"sample >>> {sample}")
        inputs_embeds = model.language_model.model.embed_tokens(input_ids)
        
        get_logger().info(f"inputs_embeds >>> {inputs_embeds}")
        print("model attributes:", [attr for attr in dir(model) if 'vision' in attr or 'tower' in attr])

        get_logger().info(f"before pixel_values dtype: {pixel_values.dtype}")
        get_logger().info(f"before vision_tower weight dtype: {model.vision_tower.patch_embed.proj.weight.dtype}")

        target_dtype = model.vision_tower.patch_embed.proj.weight.dtype
        pixel_values = pixel_values.to(target_dtype)
        get_logger().info(f"after pixel_values dtype: {pixel_values.dtype}")
        get_logger().info(f"after vision_tower weight dtype: {model.vision_tower.patch_embed.proj.weight.dtype}")



        get_logger().info("=" * 50)
        # 在处理输入后
        self.log_tensor_devices("input_ids", input_ids)
        self.log_tensor_devices("pixel_values", pixel_values)
        self.log_tensor_devices("grid_thws", grid_thws)
        self.log_tensor_devices("attention_mask", attention_mask)

        # 在 vision_tower 调用前
        self.log_tensor_devices("pixel_values (before vision_tower)", pixel_values)
        get_logger().info(f"vision_tower weight device: {model.vision_tower.patch_embed.proj.weight.device}")

        # 在 language_model 处理前
        self.log_tensor_devices("inputs_embeds", inputs_embeds)
        get_logger().info(f"language_model.embed_tokens weight device: {model.language_model.model.embed_tokens.weight.device}")
        get_logger().info("=" * 50)

        if pixel_values is None or len(pixel_values) == 0 or input_ids.shape[1] == 1:
            
            position_ids = torch.arange(
                input_ids.shape[1], device=input_ids.device
            ).unsqueeze(0).expand_as(input_ids)
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
        
        else:
            image_features = yield ProcessRequest(
                name="vision_tower",
                module=model.vision_tower,
                args=(pixel_values,),
                kwargs={"grid_thws": grid_thws} if grid_thws is not None else {},
            )

            # --- 3. Optional multimodal projector ---
            if model.mm_projector is not None:
                image_features = yield ProcessRequest(
                    name="mm_projector",
                    module=model.mm_projector,
                    args=(image_features, ),
                    kwargs={},
                )

            get_logger().info("after mm_projector")
            # Ensure consistent dtype
            inputs_embeds = inputs_embeds.to(image_features[0].dtype)

            merged_result = model._merge_input_ids_with_image_features(
                image_features=image_features,
                inputs_embeds=inputs_embeds,
                input_ids=input_ids,
                attention_mask=attention_mask if attention_mask is not None else torch.ones_like(input_ids),
                labels=None,
            )
            inputs_embeds, attention_mask, _, position_ids = merged_result
            get_logger().info(f"merged_result >>>")
            get_logger().info(merged_result)

            get_logger().info(f"inputs_embeds >>>")
            get_logger().info(inputs_embeds)
            get_logger().info(f"inputs_embeds dtype >>> {inputs_embeds.dtype}")

        get_logger().info("Before attention_mask_4d")
        attention_mask_4d = _prepare_4d_causal_attention_mask(
            attention_mask,
            (inputs_embeds.shape[0], inputs_embeds.shape[1]),
            inputs_embeds,
            past_key_values_length=0,
        )
        get_logger().info("after attention_mask_4d")
        # for name, layer in self.generate_decoder_layer(model):
        #     # Check if all submodules are on same device
        #     devices = {str(p.device) for p in layer.parameters()}
        #     get_logger().info(f"Layer {name} devices: {devices}")
            
        #     if len(devices) > 1:
        #         get_logger().warning(f"Layer {name} has mixed devices!")

        hidden_states = inputs_embeds
        get_logger().info("Before generate_decoder_layer")
        for name, layer in self.generate_decoder_layer(model):
            devices = {str(p.device) for p in layer.parameters()} 
            get_logger().info(f"Layer {name} devices: {devices}")
            get_logger().info(f"Processing layer: {name}")
            hidden_states = yield ProcessRequest(
                name=name,
                module=layer,
                args=(hidden_states,),
                kwargs={
                    "attention_mask": attention_mask_4d,
                    "position_ids": position_ids,
                    "past_key_value": None,
                    "output_attentions": False,
                    "use_cache": False,
                },
            )
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]
#  ----------


#  ===================== 已修改 ========================
    def generate_decoder_layer(
        self, model: nn.Module
    ) -> Generator[Tuple[str, nn.Module], None, None]:
        """
        Generate decoder layers, loading them on-demand.

        Similar to DeepSeekV3's approach but for Qwen3-VL.
        Each layer is loaded from safetensors file.

        Yields:
            (layer_name, layer_module) tuples
        """
        num_layers = self.config.text_config.num_hidden_layers

        for layer_idx in range(num_layers):
            name = f"language_model.model.layers.{layer_idx}"
            # Load layer if not exists
            layer = self._load_decoder_if_not_exist(model, name, layer_idx)

            yield name, layer

#  ===================== 修改, 看着好像不用改什么 ========================
    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """
        Enable/disable KV cache.

        For calibration, we typically don't need KV cache.
        """
        model.config.use_cache = need_kv_cache
        get_logger().info(f"KV cache {'enabled' if need_kv_cache else 'disabled'}")



    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config = []
        # mtp layer does not apply smooth due to the compatible with pre-refactor
        for layer_idx in range(self.config.text_config.num_hidden_layers - 1):
            # OKV_b融合的映射配置：o_proj -> kv_b_proj
            okv_b_mapping_config = MappingConfig(
                source=f"model.language_model.model.layers.{layer_idx}.self_attn.kv_b_proj",  # KV_b投影层
                targets=[f"model.language_model.model..layers.{layer_idx}.self_attn.o_proj"]  # 输出投影层
            )

            # Norm-Linear融合的映射配置1：q_a_proj, kv_a_proj_with_mqa -> input_layernorm
            norm_linear_mapping_config1 = MappingConfig(
                source=f"model.language_model.model..layers.{layer_idx}.input_layernorm",  # 第一个LayerNorm
                targets=[f"model.language_model.model..layers.{layer_idx}.self_attn.q_a_proj",
                         f"model.language_model.model..layers.{layer_idx}.self_attn.kv_a_proj_with_mqa"]  # 注意力层的Q_a,KV_a投影
            )

            # Norm-Linear融合的映射配置2：q_b_proj -> q_a_layernorm
            norm_linear_mapping_config2 = MappingConfig(
                source=f"model.language_model.model.layers.{layer_idx}.self_attn.q_a_layernorm",  # q_a_layernorm
                targets=[f"model.language_model.model.layers.{layer_idx}.self_attn.q_b_proj"]  # q_b投影
            )

            # 为当前layer添加4个配置
            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="ov",
                    mapping=okv_b_mapping_config,
                    extra_config={
                        'group_method': 'max'   
                    },
                    fusion=FusionConfig(
                        fusion_type="kv",
                        num_attention_heads=self.config.text_config.num_attention_heads,
                        num_key_value_heads=self.config.text_config.num_key_value_heads,
                        custom_config={
                            'qk_nope_head_dim': self.config.text_config.qk_nope_head_dim,
                            'v_head_dim': self.config.text_config.v_head_dim,
                        }
                    ),
                ),
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config1
                ),
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config2
                ),
            ])

        return adapter_config



    def get_ln_fuse_map(self):
        """
        Get LayerNorm-Linear fusion mapping for QuaRot.

        For Qwen3-VL, LayerNorm (RMSNorm) fusion is applied to text decoder layers:
        - input_layernorm → QKV projections
        - post_attention_layernorm → MLP gate_proj, up_proj, and router
        - Final norm → lm_head

        Visual components (merger, deepstack_merger) do NOT have LayerNorm fusion
        because they use LayerNorm within the vision encoder (before the output projection).
        The visual output projections are directly rotated (left rotation with R^T).

        Returns:
            Tuple of (pre_run_fused_ln, fused_map)
            - pre_run_fused_ln: Empty dict (no pre-run fusion)
            - fused_map: Dict mapping RMSNorm names to Linear layer names
        """
        return {}, {}

    def get_bake_names(self):
        """
        Get bake mean names for QuaRot.

        Qwen3-VL uses RMSNorm, so no bake mean is needed.

        Returns:
            Tuple of (pre_run_bake_names, bake_names)
        """
        return [], []

    def get_rotate_map(self, block_size):
        """
        Get rotation mapping for QuaRot on Qwen3-VL.

        Strategy:
        ---------
        We rotate the entire residual stream (text + fused visual features) using a global
        rotation matrix R. This requires careful handling of:

        1. Text embeddings: Right rotation (W_new = W_old @ R)
           - Output will be in rotated space

        2. Visual outputs: Left rotation (W_new = R^T @ W_old)
           - Ensures visual features enter the same rotated space as text
           - Includes: merger.linear_fc2 and deepstack_merger_list[*].linear_fc2

        3. Text decoder layers: Mixed rotations
           - Attention: QKV inputs rotated, O output rotated
           - MLP: Inputs rotated, outputs rotated
           - Maintains mathematical equivalence despite rotation

        Note on Visual Rotation:
        ------------------------
        Visual features are fused into the residual stream via masked_scatter.
        To maintain equivalence after fusion, visual outputs MUST be pre-rotated
        using left rotation (R^T @ W) before entering the stream.

        Args:
            block_size: Block size for Hadamard rotation

        Returns:
            Tuple of (pre_run_pairs, rotate_pairs):
            - pre_run_pairs: List containing embedding + visual rotations
            - rotate_pairs: List of RotatePairs for decoder layers
        """
        return [], []
#  -----------------------


#  ===================== 修改，已修改 ==================
    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        """Get weight map from model.safetensors.index.json"""
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data["weight_map"]


    def _get_state_dict(
        self, module: nn.Module, prefix: str = ""
    ) -> Dict[str, torch.Tensor]:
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
        # defaultdict(<class 'list'>, {'model-00002-of-000064.safetensors': ['self_attn.q_a_proj.weight']})
        # Load weights file by file
        state_dict = {}
        for file_name, names in tqdm(
            file_groups.items(), desc=f"Loading {prefix}", leave=False
        ):
            file_path = os.path.join(self.model_path, file_name)
            file_path = get_valid_read_path(
                file_path, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G
            )

            with safe_open(file_path, framework="pt", device="cpu") as f:
                for param_name in names:
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    state_dict[param_name] = f.get_tensor(full_name)

        return state_dict

    def _load_decoder_if_not_exist(
        self, model: nn.Module, name: str, idx: int
    ) -> nn.Module:
        """
        Load a specific decoder layer from safetensors if not already loaded.

        This method:
        1. Checks if layer already exists and is loaded
        2. If not, creates layer structure (without initializing weights)
        3. Loads weights from safetensors files
        4. Returns the loaded (and potentially converted) layer

        Args:
            model: The model
            name: Full layer name (e.g., "model.language_model.layers.0")
            idx: Layer index

        Returns:
            Loaded decoder layer module
        """
        try:
            # Try to access the layer
            decoder = model.get_submodule(name)
            # Check if it's actually loaded (not on meta device)
            try:
                _ = decoder.input_layernorm.weight.device
                # If we can access the device, layer is loaded
                get_logger().debug(f"Layer {idx} already loaded")
                return decoder
            except RuntimeError:
                # Weight is on meta device, need to load
                pass
        except AttributeError:
            # Layer doesn't exist in the module list yet
            pass

        get_logger().info(f"Loading decoder layer {idx}...")

        # Disable reset_parameters to avoid slow and unnecessary initialization
        # We will load weights from safetensors immediately after
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None), default_dtype(torch.bfloat16):
            get_logger().info(f"Creating decoder layer {idx} structure...")

            # Create layer structure (weights will be on meta or uninitialized)
            decoder = DeepseekV3DecoderLayer(self.config.text_config, layer_idx=idx)

            # Load weights from safetensors
            state_dict = self._get_state_dict(decoder, prefix=name)
            decoder.load_state_dict(state_dict)
            # auto_convert_module_fp8_to_bf16(name, decoder, str(self.model_path))
            decoder.eval()

            # Add layer to model's layer list
            module_list: nn.ModuleList = model.language_model.model.layers
            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder

            get_logger().info(f"Decoder layer {idx} loaded successfully")

        # Perform architecture adaptation if needed
        # Similar to DeepSeek-V3's MTP layer wrapping in load_mtp_if_not_load
        return decoder
#  ==================


