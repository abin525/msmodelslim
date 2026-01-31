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
from typing import List, Any, Generator, Tuple, Dict
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
import librosa
from qwen_vl_utils import process_vision_info
from qwen_omni_utils import process_mm_info
from transformers import Qwen3OmniMoeProcessor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerTextDecoderLayer
)
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from msmodelslim.core.const import DeviceType
from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func
from msmodelslim.model.interface_hub import (
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    ModelSlimPipelineInterfaceV1,
    QuaRotInterface
)
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.infra.vlm_dataset_loader import VlmCalibSample
from msmodelslim.utils.exception import UnsupportedError, InvalidDatasetError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import get_valid_read_path, json_safe_load, MAX_READ_FILE_SIZE_32G


@logger_setter()
class Qwen3OmniMoeThinkerModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    IterSmoothInterface,
    FlexSmoothQuantInterface):
    """
    Adapter for Qwen3-Omni-Moe model.
    Focuses on quantizing the 'thinker' (LLM) part for ASR scenarios.
    """

    def __init__(self, model_type: str, model_path: str, trust_remote_code: bool = False):
        self._processor = None
        self._tokenizer = None
        super().__init__(model_type, model_path, trust_remote_code)

    def get_model_pedigree(self) -> str:
        """Return model pedigree for best practice matching"""
        return 'qwen3_omni_moe_thinker'
    
    def get_model_type(self) -> str:
        """Return model type"""
        return self.model_type

    def handle_dataset(
        self,
        dataset: Any,
        device: DeviceType = DeviceType.NPU
    ) -> List[Any]:
        """
        Prepare calibration dataset for Qwen3-Omni-Moe.
        """

        # 1. Init processor (once)
        self._processor = Qwen3OmniMoeProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            local_files_only=True,
        )

        processed_data = []

        # 2. Preprocess each sample
        for item in tqdm(dataset, desc="Processing Qwen3-Omni-Moe calibration dataset"):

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
                    "role": "user",
                    "content": content
                }
            ]

            print(f"conversation: {conversation}")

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

            print("33333333333333333333333333", device)
            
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
                defaults={}
            )

            processed_data.append(processed_item)

        get_logger().info(
            f"Processed {len(processed_data)} Qwen3-Omni-Moe multimodal samples"
        )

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
        model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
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
        # 2. Audio Tower
        get_logger().info("Processing audio encoder...")
        yield ProcessRequest(
            name="audio_tower",
            module=model.audio_tower,
            args=(), kwargs={}
        )
        # 1. Visual Encoder (Includes Merger inside)
        get_logger().info("Processing image vision encoder...")
        yield ProcessRequest(
            name="visual",
            module=model.visual,
            args=(), kwargs={}
        )

        get_logger().info("Processing video vision encoder...")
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
        
        This mimics Qwen3OmniMoeThinkerForConditionalGeneration.forward() logic:
            1. Extract text embeddings
            2. Run audio encoder to get audio features  
            3. Run vision encoder to get image/video features
            4. Merge multimodal features into text embeddings (masked_scatter)
            5. Compute 3D RoPE position encoding
            6. Run each text decoder layer with proper inputs
            7. Apply final layer norm and lm_head
        
        Args:
            model: The Qwen3-Omni-Moe thinker model
            inputs: Preprocessed data from handle_dataset
        
        Yields:
            ProcessRequest with forward results
        """
        # 1. Extract first sample for calibration
        if isinstance(inputs, list):
            sample = inputs[0]
        else:
            sample = inputs
        
        # 2. Extract all inputs (following thinker.forward signature)
        input_ids = sample.get('input_ids')
        input_features = sample.get('input_features')
        pixel_values = sample.get('pixel_values')
        pixel_values_videos = sample.get('pixel_values_videos')
        image_grid_thw = sample.get('image_grid_thw')
        video_grid_thw = sample.get('video_grid_thw')
        attention_mask = sample.get('attention_mask')
        feature_attention_mask = sample.get('feature_attention_mask')
        audio_feature_lengths = sample.get('audio_feature_lengths')
        position_ids = sample.get('position_ids')
        use_audio_in_video = sample.get('use_audio_in_video', False)
        video_second_per_grid = sample.get('video_second_per_grid')
        
        # Debug: Log model device information
        logger = get_logger()
        logger.debug("=" * 80)
        logger.debug("Model Device Information:")
        try:
            # Check model root device
            if hasattr(model, 'parameters'):
                try:
                    model_device = next(model.parameters()).device
                    logger.debug(f"  model root device: {model_device}")
                except StopIteration:
                    logger.debug(f"  model root device: No parameters found")
            
            # Check audio_tower device
            if hasattr(model, 'audio_tower'):
                try:
                    if hasattr(model.audio_tower, 'parameters'):
                        try:
                            audio_tower_device = next(model.audio_tower.parameters()).device
                            logger.debug(f"  audio_tower device: {audio_tower_device}")
                        except StopIteration:
                            logger.debug(f"  audio_tower device: No parameters found")
                    # Check conv2d1 specifically
                    if hasattr(model.audio_tower, 'conv2d1'):
                        if hasattr(model.audio_tower.conv2d1, 'weight'):
                            conv2d1_device = model.audio_tower.conv2d1.weight.device
                            conv2d1_dtype = model.audio_tower.conv2d1.weight.dtype
                            logger.debug(f"  audio_tower.conv2d1.weight device: {conv2d1_device}, dtype: {conv2d1_dtype}")
                            if hasattr(model.audio_tower.conv2d1, 'bias') and model.audio_tower.conv2d1.bias is not None:
                                conv2d1_bias_device = model.audio_tower.conv2d1.bias.device
                                conv2d1_bias_dtype = model.audio_tower.conv2d1.bias.dtype
                                logger.debug(f"  audio_tower.conv2d1.bias device: {conv2d1_bias_device}, dtype: {conv2d1_bias_dtype}")
                except Exception as e:
                    logger.debug(f"  audio_tower device check failed: {e}")
            
            # Check visual device
            if hasattr(model, 'visual'):
                try:
                    if hasattr(model.visual, 'parameters'):
                        try:
                            visual_device = next(model.visual.parameters()).device
                            logger.debug(f"  visual device: {visual_device}")
                        except StopIteration:
                            logger.debug(f"  visual device: No parameters found")
                except Exception as e:
                    logger.debug(f"  visual device check failed: {e}")
            
            # Check input embeddings device
            if hasattr(model, 'get_input_embeddings'):
                try:
                    input_embeddings = model.get_input_embeddings()
                    if hasattr(input_embeddings, 'weight'):
                        emb_weight_device = input_embeddings.weight.device
                        emb_weight_dtype = input_embeddings.weight.dtype
                        logger.debug(f"  input_embeddings.weight device: {emb_weight_device}, dtype: {emb_weight_dtype}")
                except Exception as e:
                    logger.debug(f"  input_embeddings device check failed: {e}")
            
            logger.debug("=" * 80)
        except Exception as e:
            logger.warning(f"Failed to check model device information: {e}")
        
        # Debug: Log all extracted inputs
        logger.debug("=" * 80)
        logger.debug("Extracted inputs for calibration:")
        logger.debug(f"  input_ids: {input_ids}, type: {type(input_ids)}")
        if input_ids is not None and hasattr(input_ids, 'shape'):
            logger.debug(f"    shape: {input_ids.shape}, dtype: {input_ids.dtype}, device: {input_ids.device}")
        
        logger.debug(f"  input_features: {input_features}, type: {type(input_features)}")
        if input_features is not None and hasattr(input_features, 'shape'):
            logger.debug(f"    shape: {input_features.shape}, dtype: {input_features.dtype}, device: {input_features.device}")
        
        logger.debug(f"  pixel_values: {pixel_values}, type: {type(pixel_values)}")
        if pixel_values is not None and hasattr(pixel_values, 'shape'):
            logger.debug(f"    shape: {pixel_values.shape}, dtype: {pixel_values.dtype}, device: {pixel_values.device}")
        
        logger.debug(f"  pixel_values_videos: {pixel_values_videos}, type: {type(pixel_values_videos)}")
        if pixel_values_videos is not None and hasattr(pixel_values_videos, 'shape'):
            logger.debug(f"    shape: {pixel_values_videos.shape}, dtype: {pixel_values_videos.dtype}, device: {pixel_values_videos.device}")
        
        logger.debug(f"  image_grid_thw: {image_grid_thw}, type: {type(image_grid_thw)}")
        if image_grid_thw is not None and hasattr(image_grid_thw, 'shape'):
            logger.debug(f"    shape: {image_grid_thw.shape}, dtype: {image_grid_thw.dtype}")
        
        logger.debug(f"  video_grid_thw: {video_grid_thw}, type: {type(video_grid_thw)}")
        if video_grid_thw is not None and hasattr(video_grid_thw, 'shape'):
            logger.debug(f"    shape: {video_grid_thw.shape}, dtype: {video_grid_thw.dtype}")
        
        logger.debug(f"  attention_mask: {attention_mask}, type: {type(attention_mask)}")
        if attention_mask is not None and hasattr(attention_mask, 'shape'):
            logger.debug(f"    shape: {attention_mask.shape}, dtype: {attention_mask.dtype}")
        
        logger.debug(f"  feature_attention_mask: {feature_attention_mask}, type: {type(feature_attention_mask)}")
        if feature_attention_mask is not None and hasattr(feature_attention_mask, 'shape'):
            logger.debug(f"    shape: {feature_attention_mask.shape}, dtype: {feature_attention_mask.dtype}")
        
        logger.debug(f"  audio_feature_lengths: {audio_feature_lengths}, type: {type(audio_feature_lengths)}")
        if audio_feature_lengths is not None and hasattr(audio_feature_lengths, 'shape'):
            logger.debug(f"    shape: {audio_feature_lengths.shape}, dtype: {audio_feature_lengths.dtype}")
        
        logger.debug(f"  position_ids: {position_ids}, type: {type(position_ids)}")
        if position_ids is not None and hasattr(position_ids, 'shape'):
            logger.debug(f"    shape: {position_ids.shape}, dtype: {position_ids.dtype}")
        
        logger.debug(f"  use_audio_in_video: {use_audio_in_video}, type: {type(use_audio_in_video)}")
        
        logger.debug(f"  video_second_per_grid: {video_second_per_grid}, type: {type(video_second_per_grid)}")
        if video_second_per_grid is not None and hasattr(video_second_per_grid, 'shape'):
            logger.debug(f"    shape: {video_second_per_grid.shape}, dtype: {video_second_per_grid.dtype}")
        
        logger.debug("=" * 80)
        
        # 3. Get text embeddings
        inputs_embeds = model.get_input_embeddings()(input_ids)
        visual_embeds_multiscale = None
        visual_pos_masks = None
        
        # 4. Process Audio Features
        if input_features is not None:
            # Preprocess input_features following get_audio_features logic
            if feature_attention_mask is not None:
                audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
                # Permute and filter: (batch, mel_bins, seq_len) -> (mel_bins, total_valid_len)
                input_features = input_features.permute(0, 2, 1)[feature_attention_mask.bool()].permute(1, 0)
            # else: audio_feature_lengths uses value from sample (or None)
            
            # Calculate lengths after CNN (following get_audio_features logic)
            # audio_feature_lengths should be set by now (either from mask or from sample)
            feature_lens = audio_feature_lengths if audio_feature_lengths is not None else (
                feature_attention_mask.sum(-1) if feature_attention_mask is not None else None
            )
            if feature_lens is None:
                raise ValueError("Either audio_feature_lengths or feature_attention_mask must be provided for audio processing")
            
            # Debug: Log device and dtype alignment before passing to audio_tower
            logger.debug("=" * 80)
            logger.debug("Before passing input_features to audio_tower:")
            logger.debug(f"  input_features.device: {input_features.device}")
            logger.debug(f"  input_features.dtype: {input_features.dtype}")
            logger.debug(f"  input_features.shape: {input_features.shape}")
            
            # Check audio_tower device and dtype
            if hasattr(model, 'audio_tower'):
                try:
                    # Get audio_tower device
                    if hasattr(model.audio_tower, 'parameters'):
                        try:
                            audio_tower_device = next(model.audio_tower.parameters()).device
                            logger.debug(f"  audio_tower device: {audio_tower_device}")
                            logger.debug(f"  Device match: {input_features.device == audio_tower_device}")
                        except StopIteration:
                            logger.debug(f"  audio_tower device: No parameters found")
                    
                    # Get conv2d1 device and dtype
                    if hasattr(model.audio_tower, 'conv2d1'):
                        if hasattr(model.audio_tower.conv2d1, 'weight'):
                            conv2d1_device = model.audio_tower.conv2d1.weight.device
                            conv2d1_dtype = model.audio_tower.conv2d1.weight.dtype
                            logger.debug(f"  audio_tower.conv2d1.weight.device: {conv2d1_device}")
                            logger.debug(f"  audio_tower.conv2d1.weight.dtype: {conv2d1_dtype}")
                            logger.debug(f"  Device match (conv2d1): {input_features.device == conv2d1_device}")
                            logger.debug(f"  Dtype match (conv2d1): {input_features.dtype == conv2d1_dtype}")
                            
                            if hasattr(model.audio_tower.conv2d1, 'bias') and model.audio_tower.conv2d1.bias is not None:
                                conv2d1_bias_device = model.audio_tower.conv2d1.bias.device
                                conv2d1_bias_dtype = model.audio_tower.conv2d1.bias.dtype
                                logger.debug(f"  audio_tower.conv2d1.bias.device: {conv2d1_bias_device}")
                                logger.debug(f"  audio_tower.conv2d1.bias.dtype: {conv2d1_bias_dtype}")
                                logger.debug(f"  Device match (conv2d1.bias): {input_features.device == conv2d1_bias_device}")
                                logger.debug(f"  Dtype match (conv2d1.bias): {input_features.dtype == conv2d1_bias_dtype}")
                except Exception as e:
                    logger.debug(f"  Device/dtype check failed: {e}")
            
            logger.debug("=" * 80)
            
            # Note: 在 LayerWiseRunner 中，模型初始在 CPU 上，通过 LoadProcessor 逐层移动到 NPU
            # 当前 model.audio_tower 可能还在 CPU 上，这是正常的：
            # 1. LoadProcessor.preprocess() 会在处理 ProcessRequest 之前被调用，将模块移动到 NPU
            # 2. LoadProcessor 会注册 device_alignment_hook，在 forward 前自动将输入数据对齐到模块设备
            # 3. 这种设计可以节省 NPU 内存，因为只有正在使用的模块在 NPU 上
            # 
            # 因此，在 yield ProcessRequest 时，模块可能在 CPU 上，但实际执行时会在 NPU 上
            # LoadProcessor 会自动处理设备转换，device_alignment_hook 会确保输入数据在正确的设备上
            # 但是，device_alignment_hook 只对齐 device，不对齐 dtype，所以需要显式转换 dtype
            # 这不会影响精度，因为模型参数本身就是 bfloat16，输入转换为 bfloat16 是标准做法
            if hasattr(model.audio_tower, 'conv2d1') and hasattr(model.audio_tower.conv2d1, 'weight'):
                conv2d1_dtype = model.audio_tower.conv2d1.weight.dtype
                if input_features.dtype != conv2d1_dtype:
                    logger.debug(f"Converting input_features dtype from {input_features.dtype} to {conv2d1_dtype}")
                    input_features = input_features.to(conv2d1_dtype)  # float32 -> bfloat16
            elif hasattr(model.audio_tower, 'parameters'):
                try:
                    audio_tower_param_dtype = next(model.audio_tower.parameters()).dtype
                    if input_features.dtype != audio_tower_param_dtype:
                        logger.debug(f"Converting input_features dtype from {input_features.dtype} to {audio_tower_param_dtype}")
                        input_features = input_features.to(audio_tower_param_dtype)
                except StopIteration:
                    pass  # If audio_tower has no parameters, just proceed
            # Run audio encoder
            audio_features = yield ProcessRequest(
                name="audio_tower",
                module=model.audio_tower,
                args=(),
                kwargs={
                    'input_features': input_features,
                    'feature_lens': feature_lens
                }
            )
            
            # Extract last_hidden_state from audio encoder output
            # Note: audio_features 可能是字典或对象，需要兼容两种格式
            if isinstance(audio_features, dict):
                # 如果是字典，直接获取 'last_hidden_state' 键
                audio_features = audio_features.get('last_hidden_state', audio_features)
            elif hasattr(audio_features, 'last_hidden_state'):
                # 如果是对象，使用属性访问
                audio_features = audio_features.last_hidden_state
            
            # Convert to proper device/dtype
            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            
            # Get placeholder mask and merge
            _, _, audio_mask = model.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)
        
        # 5. Process Image Features
        if pixel_values is not None:
            # Run vision encoder for images
            image_embeds, image_embeds_multiscale = yield ProcessRequest(
                name="visual",
                module=model.visual,
                args=(pixel_values,),
                kwargs={'grid_thw': image_grid_thw}
            )
            
            # Convert to proper device/dtype
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            
            # Get placeholder mask and merge
            image_mask, _, _ = model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            visual_pos_masks = image_mask
            visual_embeds_multiscale = image_embeds_multiscale
        
        # 6. Process Video Features
        if pixel_values_videos is not None:
            # Run vision encoder for videos
            video_embeds, video_embeds_multiscale = yield ProcessRequest(
                name="visual",
                module=model.visual,
                args=(pixel_values_videos,),
                kwargs={'grid_thw': video_grid_thw}
            )
            
            # Convert to proper device/dtype
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            
            # Get placeholder mask and merge
            _, video_mask, _ = model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
            if visual_embeds_multiscale is None:
                visual_embeds_multiscale = video_embeds_multiscale
                visual_pos_masks = video_mask
            else:
                # Extract 1D masks if they are 3D (batch, seq_len, hidden_dim)
                image_mask_1d = image_mask[..., 0] if image_mask.ndim == 3 else image_mask
                video_mask_1d = video_mask[..., 0] if video_mask.ndim == 3 else video_mask
                
                # Merge masks: positions that have either image or video tokens
                visual_pos_masks_1d = video_mask_1d | image_mask_1d
                visual_pos_masks = video_mask | image_mask  # Keep 3D mask for compatibility
                
                # Get joint masks: which positions in visual_pos_masks are image/video tokens
                image_mask_joint = image_mask_1d[visual_pos_masks_1d]  # Boolean array of length visual_pos_masks_1d.sum()
                video_mask_joint = video_mask_1d[visual_pos_masks_1d]  # Boolean array of length visual_pos_masks_1d.sum()
                
                # Get indices for selecting from img_embed and vid_embed
                # img_embed shape is [image_mask_1d.sum(), hidden_dim]
                # We need to map positions in visual_pos_masks_1d to indices in img_embed
                # Create cumulative index: for each position, if it's an image position, assign its index in img_embed
                image_pos_indices = torch.zeros_like(image_mask_1d, dtype=torch.long)
                image_pos_indices[image_mask_1d] = torch.arange(image_mask_1d.sum(), device=image_mask_1d.device, dtype=torch.long)
                image_indices_joint = image_pos_indices[visual_pos_masks_1d]  # Shape: [visual_pos_masks_1d.sum()]
                image_indices_joint = image_indices_joint[image_mask_joint]  # Only indices where image_mask_joint is True
                
                video_pos_indices = torch.zeros_like(video_mask_1d, dtype=torch.long)
                video_pos_indices[video_mask_1d] = torch.arange(video_mask_1d.sum(), device=video_mask_1d.device, dtype=torch.long)
                video_indices_joint = video_pos_indices[visual_pos_masks_1d]  # Shape: [visual_pos_masks_1d.sum()]
                video_indices_joint = video_indices_joint[video_mask_joint]  # Only indices where video_mask_joint is True
                
                visual_embeds_multiscale_joint = ()
                for img_embed, vid_embed in zip(visual_embeds_multiscale, video_embeds_multiscale):
                    # Create joint embedding tensor with size matching visual_pos_masks_1d.sum()
                    embed_joint = img_embed.new_zeros(visual_pos_masks_1d.sum(), img_embed.shape[-1])
                    
                    # Fill image positions: select from img_embed using correct indices
                    if image_mask_joint.any() and len(image_indices_joint) > 0:
                        embed_joint[image_mask_joint, :] = img_embed[image_indices_joint, :]
                    
                    # Fill video positions: select from vid_embed using correct indices
                    if video_mask_joint.any() and len(video_indices_joint) > 0:
                        embed_joint[video_mask_joint, :] = vid_embed[video_indices_joint, :]
                    
                    visual_embeds_multiscale_joint = visual_embeds_multiscale_joint + (embed_joint,)
                visual_embeds_multiscale = visual_embeds_multiscale_joint
        
        # 7. Update audio_feature_lengths from mask if needed
        # Note: audio_feature_lengths is already calculated in step 4 if input_features is not None
        # Only calculate here if input_features is None (no audio processing in step 4)
        if input_features is None:
            if feature_attention_mask is not None:
                audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
            # else: audio_feature_lengths remains as from sample (or None)
        
        # 8. Compute 3D RoPE position IDs
        if attention_mask is not None and position_ids is None:
            # Compute position_ids using get_rope_index
            delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
            position_ids, rope_deltas = model.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask,
                use_audio_in_video,
                audio_feature_lengths,
                video_second_per_grid,
            )
            rope_deltas = rope_deltas - delta0
            model.rope_deltas = rope_deltas
        
        # Expand position_ids to 3D if needed (for mROPE)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        
        # Extract text position ids (for causal mask creation)
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]
        
        # 9. Create cache_position
        cache_position = torch.arange(
            0, inputs_embeds.shape[1], device=inputs_embeds.device
        )
        
        # 10. Create 4D causal attention mask
        # This follows Qwen2_5OmniThinkerTextModel.forward logic
        attention_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=text_position_ids,
        )
        
        # 12. Process each decoder layer
        hidden_states = inputs_embeds

         # 11. Create position embeddings (shared across all layers)
        position_embeddings = model.model.rotary_emb(hidden_states, position_ids)
        
        # Ensure position_embeddings is a tuple (required by forward signature)
        if not isinstance(position_embeddings, tuple):
            # If rotary_emb returns a single tensor, wrap it in a tuple
            # This should not happen for Qwen3OmniMoe, but handle it just in case
            get_logger().warning(
                f"position_embeddings is not a tuple (type: {type(position_embeddings)}), "
                "this may cause issues with Qwen3OmniMoeThinkerTextDecoderLayer.forward"
            )
        # CRITICAL: Ensure position_embeddings are on the correct device
        # rotary_emb may return tensors on meta device if the module is on meta,
        # so we need to explicitly move them to the same device as inputs_embeds
        target_device = inputs_embeds.device
        target_dtype = inputs_embeds.dtype
        
        if isinstance(position_embeddings, tuple):
            # Move each tensor in the tuple to the correct device and dtype
            position_embeddings = tuple(
                pe.to(device=target_device, dtype=target_dtype) if hasattr(pe, 'to') else pe
                for pe in position_embeddings
            )
        elif hasattr(position_embeddings, 'to'):
            # Single tensor, move to correct device and dtype
            position_embeddings = position_embeddings.to(device=target_device, dtype=target_dtype)
        
        # Debug: Log position_embeddings info
        logger = get_logger()
        logger.debug(f"position_embeddings type: {type(position_embeddings)}")
        if isinstance(position_embeddings, tuple):
            logger.debug(f"position_embeddings is tuple with {len(position_embeddings)} elements")
            for i, pe in enumerate(position_embeddings):
                if hasattr(pe, 'shape'):
                    logger.debug(f"  position_embeddings[{i}] shape: {pe.shape}, dtype: {pe.dtype}, device: {pe.device}")
        elif hasattr(position_embeddings, 'shape'):
            logger.debug(f"position_embeddings shape: {position_embeddings.shape}, dtype: {position_embeddings.dtype}, device: {position_embeddings.device}")
        
        # Validate position_embeddings before passing to layers
        if position_embeddings is None:
            raise ValueError("position_embeddings cannot be None for Qwen3OmniMoeThinkerTextDecoderLayer")

        for layer_idx, (name, layer) in enumerate(self.generate_decoder_layer(model)):
            # Yield layer result
            # CRITICAL: position_embeddings must be the second positional argument
            # According to Qwen3OmniMoeThinkerTextDecoderLayer.forward signature:
            # forward(self, hidden_states, position_embeddings, attention_mask=..., ...)
            # Ensure we pass it as a tuple element in args
            hidden_states = yield ProcessRequest(
                name=name,
                module=layer,
                args=(hidden_states, ),
                kwargs={
                    'position_embeddings': position_embeddings,
                    'attention_mask': attention_mask,
                    'position_ids': text_position_ids,
                    'past_key_values': None,
                    'cache_position': cache_position
                }
            )
            if visual_embeds_multiscale is not None and layer_idx in range(len(visual_embeds_multiscale)):
                hidden_states = model.model._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    visual_embeds_multiscale[layer_idx],
                )
            # Extract hidden states from layer output
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]
        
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

            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=audio_attn_norm_linear_mapping_config
                )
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
                    f"visual.blocks.{layer_idx}.mlp.linear_fc1"
                ]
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
                )
            ])
        # Text decoder layers
        for layer_idx in range(text_config.num_hidden_layers):
            # Norm-Linear: input_layernorm -> QKV
            text_attn_norm_linear_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj"
                ]
            )
             # OV fusion: V -> O
            text_attn_ov_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.v_proj",
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]
            )


            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=text_attn_norm_linear_mapping_config
                ),
                AdapterConfig(
                    subgraph_type="ov",
                    mapping=text_attn_ov_mapping_config,
                    extra_config={
                        'group_method': 'max'
                    }
                )
            ])

            if layer_idx not in text_config.mlp_only_layers:
                if (layer_idx + 1) % text_config.decoder_sparse_step != 0:
                    # Regular MLP layer
                    mlp_post_attention_layernorm_mapping_config = MappingConfig(
                        source=f"model.layers.{layer_idx}.post_attention_layernorm",
                        targets=[
                            f"model.layers.{layer_idx}.mlp.gate_proj",
                            f"model.layers.{layer_idx}.mlp.up_proj"
                        ]
                    )
                    mlp_up_down_mapping_config = MappingConfig(
                        source=f"model.layers.{layer_idx}.mlp.up_proj",
                        targets=[f"model.layers.{layer_idx}.mlp.down_proj"]
                    )
                    adapter_config.extend([
                        AdapterConfig(
                            subgraph_type="norm-linear",
                            mapping=mlp_post_attention_layernorm_mapping_config
                        ),
                        AdapterConfig(
                            subgraph_type="up-down",
                            mapping=mlp_up_down_mapping_config
                        )
                    ])
                elif text_config.num_experts:
                    for expert_idx in range(text_config.num_experts):
                        moe_up_down_mapping_config = MappingConfig(
                            source=f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.up_proj",
                            targets=[f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.down_proj"]
                        )
                        adapter_config.extend([
                            AdapterConfig(
                                subgraph_type="up-down",
                                mapping=moe_up_down_mapping_config
                            )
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

            # 3. 正确创建 Decoder
            decoder = Qwen3OmniMoeThinkerTextDecoderLayer(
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
                f"Decoder layer {idx} loaded successfully (Qwen3-Omni-Moe)"
            )

        return decoder