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
Step-3.7-Flash V1 Framework Adapter

Multi-modal VLM adapter for Step-3.7-Flash models with:
- Standard full model loading (vision encoder + text decoder)
- Automatic MoE 3D weight conversion for quantization compatibility
- MTP (Multi-Token Prediction) layer support
- Multimodal calibration dataset handling
- IterSmooth, FlexSmoothQuant, and QuaRot integration

Architecture:
    model.vision_model (StepRoboticsVisionEncoder)
    model.vit_large_projector (nn.Linear) - Vision projection
    model.language_model (Step3p7TextModel)
        model.language_model.layers[i] (Step3p7DecoderLayer)
            - Attention: GQA, sliding window, QK-norm, head-wise gate
            - MoE layers: moe (Step3p7MoEMLP) + share_expert (Step3p7MLP)
            - Non-MoE layers: mlp (Step3p7MLP)
    lm_head (nn.Linear)
"""

import gc
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import List, Any, Generator, Dict
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForCausalLM

from msmodelslim.core.const import DeviceType
from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    transformers_generated_forward_func,
)
from msmodelslim.model.interface_hub import (
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    ModelSlimPipelineInterfaceV1,
)
from msmodelslim.processor.quarot import QuaRotInterface
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import get_valid_read_path, json_safe_load, MAX_READ_FILE_SIZE_32G

from .moe_utils import convert_step3p7_moe_to_unpacked
from .step3p7_mtp import Step3p7MTPModule


# pylint: disable=too-many-ancestors
@logger_setter()
class Step3_7FlashModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    QuaRotInterface,
):
    """
    V1 Framework adapter for Step-3.7-Flash models.

    Key features:
    - Standard full model loading (vision encoder + text decoder)
    - Automatic MoE 3D weight conversion for quantization compatibility
    - MTP (Multi-Token Prediction) layer support
    - Multimodal calibration dataset support

    Architecture:
        model.vision_model (VisionEncoder) - Vision encoder
        model.language_model.layers[i] (Step3p7DecoderLayer) - Text decoder layers
    """

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._processor = None
        self._tokenizer = None
        super().__init__(model_type, model_path, trust_remote_code)

        # MTP configuration
        self.mtp_start_layer = self.config.text_config.num_hidden_layers
        self.mtp_layer_num = getattr(self.config.text_config, 'num_nextn_predict_layers', 3)

    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return 'step3_7_flash'

    # ============================================================
    # Dataset Handling
    # ============================================================

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """
        Handle multimodal VLM calibration dataset.

        Supported sample structure:
            VlmCalibSample(text: str, image: str)

        Uses Step3VLProcessor to process image+text pairs.
        Returns a list of processor-ready dicts for LayerWiseRunner.
        """
        self._processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            local_files_only=True,
        )

        # Validate: requires image+text pairs
        for item in dataset:
            is_dc = isinstance(item, VlmCalibSample)
            image_path = item.image if is_dc else item.get('image')
            text = item.text if is_dc else item.get('text')
            if image_path is None or text is None:
                raise UnsupportedError(
                    "Step-3.7-Flash adapter requires both image and text for calibration.",
                    action="Please use multimodal (image+text) calibration data."
                )

        processed_data = []
        for item in tqdm(dataset, desc="Processing calibration dataset"):
            image_path = get_valid_read_path(item.image)
            text = item.text

            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": text},
                ]
            }]

            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )

            processed_item = self._collect_inputs_to_device(
                inputs,
                device,
                keys=[
                    'input_ids',
                    'attention_mask',
                    'position_ids',
                    'pixel_values',
                    'patch_pixel_values',
                    'num_patches',
                    'cache_position',
                    'logits_to_keep',
                ],
                defaults={'logits_to_keep': 0},
            )
            processed_data.append(processed_item)

        get_logger().info("Processed %s multimodal VLM samples", len(processed_data))
        return processed_data

    # ============================================================
    # Model Initialization
    # ============================================================

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        Initialize Step-3.7-Flash model with full loading.

        Steps:
        1. Load full model (vision encoder + all text decoder layers)
        2. Convert MoE 3D weights to standard nn.Linear layers
        3. Load MTP (Multi-Token Prediction) layers
        """
        get_logger().info("Initializing Step-3.7-Flash model...")

        self.model_path = get_valid_read_path(
            str(self.model_path), is_dir=True, check_user_stat=True
        )

        self.config.use_cache = False  # Disable cache for calibration
        self.config.text_config.use_cache = False

        # Propagate head info to top-level config for OV smoothing compatibility
        self.config.num_attention_heads = self.config.text_config.num_attention_heads

        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            config=self.config,
            trust_remote_code=self.trust_remote_code,
            local_files_only=True,
            torch_dtype="auto",
            device_map="cpu",
            attn_implementation='eager',
        ).eval()

        # Step 1: Convert MoE layers (3D -> Linear)
        get_logger().info("Converting MoE layers to unstacked format...")
        convert_step3p7_moe_to_unpacked(model, self.config)

        # Step 2: Load MTP layers (ignored during from_pretrained)
        get_logger().info("Loading MTP layers...")
        self._load_mtp_layers(model)

        get_logger().info("Model initialization completed.")
        return model

    def _load_mtp_layers(self, model: nn.Module) -> None:
        """
        Load MTP (Multi-Token Prediction) layers from safetensors.

        MTP layers at indices [num_hidden_layers .. num_hidden_layers+num_nextn_predict_layers-1]
        are ignored by the model's _keys_to_ignore_on_load_unexpected, so we
        must load them manually.
        """
        mtp_start = self.mtp_start_layer
        mtp_count = self.mtp_layer_num

        # Load only MTP layer weights from safetensors (avoid re-loading all 45 layers)
        weight_map = self._get_weight_map()
        mtp_load_dict = {}

        for mtp_offset in range(mtp_count):
            mtp_layer_idx = mtp_start + mtp_offset
            mtp = Step3p7MTPModule(self.config.text_config, layer_idx=mtp_layer_idx)
            model.model.language_model.layers.append(mtp)

            # Collect MTP-layer-only parameter names
            for mtp_name, _ in mtp.named_parameters():
                # Safetensors key: model.layers.{idx}.{param_name}
                # (checkpoint conversion: model.language_model.layers.X -> model.layers.X)
                mtp_safetensors_key = f"model.layers.{mtp_layer_idx}.{mtp_name}"
                if mtp_safetensors_key not in weight_map:
                    get_logger().warning(
                        "MTP parameter not found in weight_map: %s", mtp_safetensors_key
                    )
                    continue

                file_name = weight_map[mtp_safetensors_key]
                file_path = os.path.join(self.model_path, file_name)
                file_path = get_valid_read_path(
                    file_path, extensions='safetensors', size_max=MAX_READ_FILE_SIZE_32G
                )

                with safe_open(file_path, framework='pt', device='cpu') as f:
                    mtp_load_dict[f"layers.{mtp_layer_idx}.{mtp_name}"] = (
                        f.get_tensor(mtp_safetensors_key)
                    )

        if mtp_load_dict:
            model.model.language_model.load_state_dict(mtp_load_dict, strict=False)
            get_logger().info(
                "Loaded %s MTP layer parameters (%s layers).",
                len(mtp_load_dict), mtp_count,
            )
        else:
            get_logger().warning("No MTP layer parameters were loaded.")

    # ============================================================
    # Model Visit / Forward
    # ============================================================

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """
        Generate model visit pipeline for layer-wise processing.

        Yields all text decoder layers using standard visit function.
        The vision encoder is processed as part of the full model.
        """
        get_logger().info("Generating model visit for text decoder layers...")
        yield from generated_decoder_layer_visit_func(model)

    def generate_model_forward(
        self,
        model: nn.Module,
        inputs: Any,
    ) -> Generator[ProcessRequest, Any, None]:
        """
        Generate model forward pipeline for calibration.

        Uses transformers_generated_forward_func which hooks into the first
        decoder layer. The full model forward handles vision encoding and
        visual feature fusion automatically.
        """
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """Enable/disable KV cache for calibration."""
        model.config.use_cache = need_kv_cache
        if hasattr(model.config, 'text_config'):
            model.config.text_config.use_cache = need_kv_cache
        get_logger().info("KV cache %s", "enabled" if need_kv_cache else "disabled")

    # ============================================================
    # Adapter Config for Subgraph (IterSmooth)
    # ============================================================

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """
        Get adapter config for subgraph-based anti-outlier processing (iter_smooth).

        Defines subgraph structure for norm-linear, ov, and up-down fusions
        across all text decoder layers.

        Layer types:
        - MoE layers (3-44): moe (3D experts) + share_expert
        - Non-MoE layers (0-2): mlp
        """
        adapter_config = []
        text_config = self.config.text_config
        num_layers = text_config.num_hidden_layers

        # Determine MoE layer indices
        moe_layers_enum = getattr(text_config, 'moe_layers_enum', None)
        if moe_layers_enum is not None:
            if isinstance(moe_layers_enum, str):
                moe_layers_idx = set(int(i) for i in moe_layers_enum.strip().split(','))
            else:
                moe_layers_idx = set(int(i) for i in moe_layers_enum)
        else:
            moe_layers_idx = set(range(1, num_layers))

        for layer_idx in range(num_layers):
            prefix = f"model.language_model.layers.{layer_idx}"

            # ---- Attention subgraphs ----
            # Norm-Linear: input_layernorm -> QKV
            adapter_config.append(
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(
                        source=f"{prefix}.input_layernorm",
                        targets=[
                            f"{prefix}.self_attn.q_proj",
                            f"{prefix}.self_attn.k_proj",
                            f"{prefix}.self_attn.v_proj",
                        ],
                    ),
                )
            )

            # OV fusion is SKIPPED for Step-3.7-Flash because of GQA:
            # v_proj output dim = num_kv_heads * head_dim = 8 * 128 = 1024
            # o_proj input  dim = num_attn_heads * head_dim = 64 * 128 = 8192
            # The dimension mismatch (1024 vs 8192) causes NPU broadcast error
            # during OV smoothing scale decomposition.

            # ---- FFN subgraphs ----
            if layer_idx in moe_layers_idx:
                # MoE layer: post_attention_layernorm -> shared expert gate/up + router
                shared_prefix = f"{prefix}.share_expert"
                adapter_config.append(
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(
                            source=f"{prefix}.post_attention_layernorm",
                            targets=[
                                f"{shared_prefix}.gate_proj",
                                f"{shared_prefix}.up_proj",
                                f"{prefix}.moe.gate",
                            ],
                        ),
                    )
                )

                # Up-Down for shared expert
                adapter_config.append(
                    AdapterConfig(
                        subgraph_type="up-down",
                        mapping=MappingConfig(
                            source=f"{shared_prefix}.up_proj",
                            targets=[f"{shared_prefix}.down_proj"],
                        ),
                    )
                )

                # Norm-Linear for all MoE experts (consolidated into one subgraph per layer)
                # All 288 experts share the same post_attention_layernorm source.
                expert_norm_targets = []
                expert_up_down_pairs = []
                for expert_idx in range(text_config.moe_num_experts):
                    ep = f"{prefix}.moe.experts.{expert_idx}"
                    expert_norm_targets.extend([f"{ep}.gate_proj", f"{ep}.up_proj"])
                    expert_up_down_pairs.append((f"{ep}.up_proj", f"{ep}.down_proj"))

                adapter_config.append(
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(
                            source=f"{prefix}.post_attention_layernorm",
                            targets=expert_norm_targets,
                        ),
                    )
                )
                # Up-Down for each expert (individual pairs)
                for up_name, down_name in expert_up_down_pairs:
                    adapter_config.append(
                        AdapterConfig(
                            subgraph_type="up-down",
                            mapping=MappingConfig(
                                source=up_name,
                                targets=[down_name],
                            ),
                        )
                    )
            else:
                # Non-MoE layer: standard MLP
                mlp_prefix = f"{prefix}.mlp"
                adapter_config.append(
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(
                            source=f"{prefix}.post_attention_layernorm",
                            targets=[
                                f"{mlp_prefix}.gate_proj",
                                f"{mlp_prefix}.up_proj",
                            ],
                        ),
                    )
                )
                adapter_config.append(
                    AdapterConfig(
                        subgraph_type="up-down",
                        mapping=MappingConfig(
                            source=f"{mlp_prefix}.up_proj",
                            targets=[f"{mlp_prefix}.down_proj"],
                        ),
                    )
                )

        return adapter_config

    # ============================================================
    # QuaRot: LayerNorm Fusion Map
    # ============================================================

    def get_ln_fuse_map(self):
        """
        Get LayerNorm-Linear fusion mapping for QuaRot.

        Text decoder:
        - input_layernorm -> Q, K, V projections
        - post_attention_layernorm -> MoE experts (gate_proj, up_proj), router, shared expert
        - Final norm -> lm_head

        Vision encoder: No LayerNorm fusion (direct left rotation with R^T).
        """
        return {}, _get_step3p7_ln_fuse_map(self.config.text_config)

    def get_bake_names(self):
        """
        Get bake mean names for QuaRot.

        Step-3.7-Flash uses RMSNorm, so no bake mean is needed.
        """
        return [], []

    # ============================================================
    # QuaRot: Rotation Map
    # ============================================================

    def get_rotate_map(self, block_size):
        """
        Get rotation mapping for QuaRot on Step-3.7-Flash.

        Strategy:
        ---------
        Apply a global rotation R to the residual stream.

        Pre-run phase:
        - Text embeddings: Right rotation (W_new = W_old @ R)
        - Vision projector: Left rotation (W_new = R^T @ W_old)
            Ensures visual features enter the same rotated space as text

        Main rotation (per decoder layer):
        - Attention QKV: Right rotation
        - Attention O: Left rotation
        - MoE experts (gate_proj, up_proj): Right rotation
        - MoE experts (down_proj): Left rotation
        - Shared expert (gate_proj, up_proj): Right rotation
        - Shared expert (down_proj): Left rotation
        - MLP (gate_proj, up_proj): Right rotation
        - MLP (down_proj): Left rotation
        - Router (gate): Right rotation
        - lm_head: Right rotation

        OV special rotation (rot_uv):
        - v_proj: Left rotation
        - o_proj: Right rotation

        Args:
            block_size: Block size for Hadamard rotation

        Returns:
            Tuple of (pre_run_pairs, rotate_pairs)
        """
        pre_run, rot_pairs = _get_step3p7_rotate_map(self.config, block_size)
        return [pre_run], [pair for pair in rot_pairs.values()]

    # ============================================================
    # Weight Loading Utilities (for MTP)
    # ============================================================

    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        """Get weight map from model.safetensors.index.json"""
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data['weight_map']

    def _get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
        """
        Load state dict for a specific module from safetensors files.

        Handles the checkpoint conversion mapping internally:
        - Keys in safetensors use the checkpoint format (e.g., 'model.layers.0.*')
        - Keys in the loaded model use the model format (e.g., 'model.language_model.layers.0.*')
        """
        weight_map = self._get_weight_map()

        # Collect all parameter names in the module that have corresponding safetensors entries
        param_names = {}
        for name, _ in module.named_parameters():
            # Try direct lookup first
            full_name = f"{prefix}.{name}" if prefix else name
            if full_name in weight_map:
                param_names[name] = full_name
                continue

            # Try checkpoint conversion: model.language_model.X -> model.X
            # The safetensors store 'model.layers.X' but the model has 'model.language_model.layers.X'
            ckpt_name = full_name.replace("model.language_model.", "model.", 1)
            if ckpt_name in weight_map:
                param_names[name] = ckpt_name
                continue

            # Try with 'language_model.' prefix stripped
            if full_name.startswith("model.language_model."):
                alt_name = full_name[len("model.language_model."):]
                if alt_name in weight_map:
                    param_names[name] = alt_name
                    continue

        # Group by safetensors file
        file_groups = defaultdict(list)
        for param_name, safetensors_key in param_names.items():
            file_name = weight_map[safetensors_key]
            file_groups[file_name].append((param_name, safetensors_key))

        # Load weights file by file
        state_dict = {}
        for file_name, items in tqdm(
            file_groups.items(), desc=f"Loading {prefix}", leave=False
        ):
            file_path = os.path.join(self.model_path, file_name)
            file_path = get_valid_read_path(
                file_path, extensions='safetensors', size_max=MAX_READ_FILE_SIZE_32G
            )

            with safe_open(file_path, framework='pt', device='cpu') as f:
                for param_name, safetensors_key in items:
                    state_dict[safetensors_key] = f.get_tensor(safetensors_key)

        return state_dict


# ============================================================
# Helper Functions
# ============================================================


def _get_step3p7_ln_fuse_map(text_config):
    """
    Get LayerNorm-Linear fusion mapping for Step-3.7-Flash text decoder.

    After MoE conversion (3D -> Linear), the expert weights are at:
        model.language_model.layers.{i}.moe.experts.{j}.gate_proj/up_proj/down_proj

    Args:
        text_config: Step3p7TextConfig

    Returns:
        Dict mapping RMSNorm names to Linear layer names
    """
    ln_linear_map = {}

    # Determine MoE layer indices
    moe_layers_enum = getattr(text_config, 'moe_layers_enum', None)
    if moe_layers_enum is not None:
        if isinstance(moe_layers_enum, str):
            moe_layers_idx = set(int(i) for i in moe_layers_enum.strip().split(','))
        else:
            moe_layers_idx = set(int(i) for i in moe_layers_enum)
    else:
        moe_layers_idx = set(range(1, text_config.num_hidden_layers))

    for layer_idx in range(text_config.num_hidden_layers):
        prefix = f"model.language_model.layers.{layer_idx}"

        # Attention: input_layernorm -> QKV projections
        ln_linear_map[f"{prefix}.input_layernorm"] = [
            f"{prefix}.self_attn.q_proj",
            f"{prefix}.self_attn.k_proj",
            f"{prefix}.self_attn.v_proj",
        ]

        if layer_idx in moe_layers_idx:
            # MoE experts: post_attention_layernorm -> all expert gate_proj + up_proj
            expert_targets = []
            for expert_idx in range(text_config.moe_num_experts):
                expert_targets.append(
                    f"{prefix}.moe.experts.{expert_idx}.gate_proj"
                )
                expert_targets.append(
                    f"{prefix}.moe.experts.{expert_idx}.up_proj"
                )

            # Shared expert gate_proj + up_proj
            expert_targets.append(f"{prefix}.share_expert.gate_proj")
            expert_targets.append(f"{prefix}.share_expert.up_proj")

            # Router
            expert_targets.append(f"{prefix}.moe.gate")

            ln_linear_map[f"{prefix}.post_attention_layernorm"] = expert_targets
        else:
            # Non-MoE: post_attention_layernorm -> mlp gate_proj + up_proj
            ln_linear_map[f"{prefix}.post_attention_layernorm"] = [
                f"{prefix}.mlp.gate_proj",
                f"{prefix}.mlp.up_proj",
            ]

    # Final norm -> lm_head
    ln_linear_map["model.language_model.norm"] = ['lm_head']

    return ln_linear_map


def _get_step3p7_rotate_map(config, block_size):
    """
    Get rotation mapping for QuaRot on Step-3.7-Flash.

    Pre-run:
    - embed_tokens (right_rot): W_new = W_old @ R
    - vit_large_projector (left_rot): W_new = R^T @ W_old

    Main rotation (per layer):
    - QKV + g_proj (right_rot)
    - O (left_rot)
    - MoE experts gate/up (right_rot), down (left_rot)
    - Share expert gate/up (right_rot), down (left_rot)
    - MLP gate/up (right_rot), down (left_rot)
    - Router (right_rot)
    - lm_head (right_rot)

    OV special:
    - v_proj (left_rot), o_proj (right_rot)

    Args:
        config: Full model config (Step3p7Config)
        block_size: Block size for Hadamard rotation

    Returns:
        Tuple of (pre_run, rot_pairs)
    """
    text_config = config.text_config

    # Create rotation matrices
    rot = QuaRotInterface.get_rotate_command(
        size=text_config.hidden_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        block_size=block_size,
    )
    rot_uv = QuaRotInterface.get_rotate_command(
        size=text_config.head_dim,
        mode=QuaRotInterface.QuaRotMode.BLOCK_HADAMARD_SHIFTED,
        block_size=block_size,
    )

    # ---- Pre-run phase ----
    left_rot = {}
    right_rot = {}

    # Text embedding: right rotation (output enters rotated space)
    right_rot["model.language_model.embed_tokens"] = rot

    # Vision projector: left rotation (output enters rotated space)
    # vit_large_projector: (hidden_size, vision_width*4) -> forward y = x @ W.T
    # We want y' = y @ R, so W'^T = W.T @ R, i.e., W' = R^T @ W
    left_rot["model.vit_large_projector"] = rot

    pre_run = QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)

    # ---- Main rotation phase ----
    # Determine MoE layer indices
    moe_layers_enum = getattr(text_config, 'moe_layers_enum', None)
    if moe_layers_enum is not None:
        if isinstance(moe_layers_enum, str):
            moe_layers_idx = set(int(i) for i in moe_layers_enum.strip().split(','))
        else:
            moe_layers_idx = set(int(i) for i in moe_layers_enum)
    else:
        moe_layers_idx = set(range(1, text_config.num_hidden_layers))

    left_rot_main = {}
    right_rot_main = {}

    # lm_head: right rotation (final output in rotated space)
    right_rot_main["lm_head"] = rot

    for layer_idx in range(text_config.num_hidden_layers):
        prefix = f"model.language_model.layers.{layer_idx}"

        # Attention: QKV + g_proj right rotation, O left rotation
        right_rot_main[f"{prefix}.self_attn.q_proj"] = rot
        right_rot_main[f"{prefix}.self_attn.k_proj"] = rot
        right_rot_main[f"{prefix}.self_attn.v_proj"] = rot

        if text_config.use_head_wise_attn_gate:
            right_rot_main[f"{prefix}.self_attn.g_proj"] = rot

        left_rot_main[f"{prefix}.self_attn.o_proj"] = rot

        if layer_idx in moe_layers_idx:
            # MoE experts (after conversion: experts.{j}.gate_proj/up_proj/down_proj)
            for expert_idx in range(text_config.moe_num_experts):
                right_rot_main[
                    f"{prefix}.moe.experts.{expert_idx}.gate_proj"
                ] = rot
                right_rot_main[
                    f"{prefix}.moe.experts.{expert_idx}.up_proj"
                ] = rot
                left_rot_main[
                    f"{prefix}.moe.experts.{expert_idx}.down_proj"
                ] = rot

            # Shared expert
            right_rot_main[f"{prefix}.share_expert.gate_proj"] = rot
            right_rot_main[f"{prefix}.share_expert.up_proj"] = rot
            left_rot_main[f"{prefix}.share_expert.down_proj"] = rot

            # Router
            right_rot_main[f"{prefix}.moe.gate"] = rot
        else:
            # Non-MoE MLP
            right_rot_main[f"{prefix}.mlp.gate_proj"] = rot
            right_rot_main[f"{prefix}.mlp.up_proj"] = rot
            left_rot_main[f"{prefix}.mlp.down_proj"] = rot

    rot_pairs = {}
    rot_pairs['rot'] = QuaRotInterface.RotatePair(
        left_rot=left_rot_main, right_rot=right_rot_main
    )

    # ---- OV special rotation ----
    left_rot_uv = {}
    right_rot_uv = {}
    for layer_idx in range(text_config.num_hidden_layers):
        prefix = f"model.language_model.layers.{layer_idx}"
        left_rot_uv[f"{prefix}.self_attn.v_proj"] = rot_uv
        right_rot_uv[f"{prefix}.self_attn.o_proj"] = rot_uv

    rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(
        left_rot=left_rot_uv, right_rot=right_rot_uv
    )

    return pre_run, rot_pairs