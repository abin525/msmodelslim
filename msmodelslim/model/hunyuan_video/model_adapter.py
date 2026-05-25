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

from cmath import inf
import logging
import os
import random
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Generator, List, Literal, Callable

import torch
from torch import nn, distributed as dist
from tqdm import tqdm
from pydantic import BaseModel, ConfigDict, ValidationError

from msmodelslim.core.const import DeviceType
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.common.layer_wise_forward import TransformersForwardBreak, \
    generated_decoder_layer_visit_func_with_keyword
from msmodelslim.utils.cache import to_device
from msmodelslim.utils.exception import InvalidModelError, SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import logger_setter, get_logger
from ..interface_hub import ModelInfoInterface, MultimodalSDPipelineInterface, FA3QuantAdapterInterface, FA3QuantPlaceHolder, \
    OnlineQuaRotInterface
from .constants import (
    DIT_WEIGHT_REL,
    PLACEHOLDER_PROMPT,
    TASK_CONFIG,
    TEXT_ENCODER_2_PATH_REL,
    TEXT_ENCODER_PATH_REL,
    VAE_PATH_REL,
)

SUPPORTED_TASKS = ['hunyuan_video']


@logger_setter()
class HunyuanVideoModelAdapter(BaseModelAdapter,
                          ModelInfoInterface,
                          MultimodalSDPipelineInterface,
                          FA3QuantAdapterInterface,
                          OnlineQuaRotInterface,
                          ):
    class HunyuanVideoInferenceConfig(BaseModel):
        # 迁移期兼容旧 YAML 的 model_config：允许额外字段透传到 configure_runtime。
        model_config = ConfigDict(extra="allow")
        video_size: Tuple[int, int] | List[int] | None = None
        video_length: int | None = None
        infer_steps: int | None = None
        seed: int | None = None
        neg_prompt: str | None = None
        cfg_scale: float | None = None
        embedded_cfg_scale: float | None = None
        num_videos: int | None = None
        flow_shift: float | None = None
        batch_size: int | None = None

 

    def __init__(self,
                 model_type: str,
                 model_path: Path,
                 trust_remote_code: bool = False):
        super().__init__(model_type, model_path, trust_remote_code)
        self.pipeline = None
        self.transformer = None
        self.model_args = None

        self._check_import_dependency()
        self.model_args = self._parse_args_from_hyvideo(self._build_default_quant_cli())

    def get_model_type(self) -> str:
        return self.model_type
    
    def get_model_pedigree(self) -> str:
        return 'hunyuan_video'
    
    def validate_calib_samples(self, samples: List[VlmCalibSample]) -> List[VlmCalibSample]:
        for idx, sample in enumerate(samples):
            if not isinstance(sample.text, str) or not sample.text.strip():
                raise SchemaValidateError(
                    f"hunyuan_video sample[{idx}] requires non-empty text",
                    action="Provide text in dataset entries (index.jsonl / VlmCalibSample.text).",
                )
            if sample.image is not None:
                raise SchemaValidateError(
                    f"hunyuan_video sample[{idx}] must not include image",
                    action="HunyuanVideo T2V calibration is text-only; remove image from dataset.",
                )
        return samples

    def handle_dataset(
        self,
        dataset: Any,
        device: DeviceType = DeviceType.NPU,
    ) -> List[VlmCalibSample]:
        _ = device
        if dataset is None:
            return []
        if isinstance(dataset, VlmCalibSample):
            return self.validate_calib_samples([dataset])
        return self.validate_calib_samples(list(dataset))

    def init_model(self, device: DeviceType = DeviceType.NPU) -> Dict[str, nn.Module]:
        _ = device
        self._load_pipeline()
        self._setup_cache()
        return {'': self.transformer}
    
    def generate_model_forward(self, model: torch.nn.Module,
                               inputs: Any,
                               ) -> Generator[ProcessRequest, Any, None]:
        transformer_blocks = [
            (name, module)
            for name, module in model.named_modules()
            if "streamblock" in module.__class__.__name__.lower()
        ]
        first_block_input = None

        def break_hook(module: nn.Module, hook_args: Tuple[Any, ...], hook_kwargs: Dict[str, Any]):
            nonlocal first_block_input
            first_block_input = (hook_args, hook_kwargs,)
            raise TransformersForwardBreak()

        hooks = [transformer_blocks[0][1].register_forward_pre_hook(break_hook, with_kwargs=True)]

        try:
            if isinstance(inputs, list) or isinstance(inputs, tuple):
                model(*inputs)
            elif isinstance(inputs, dict):
                model(**inputs)
            else:
                model(inputs)
        except TransformersForwardBreak:
            pass
        except Exception as e:
            raise e
        finally:
            for hook in hooks:
                hook.remove()

        if first_block_input is None:
            raise InvalidModelError("Can't get first block input.", action="Please check the model and input")

        first_block_input = to_device(first_block_input, 'cpu')
        current_inputs = first_block_input

        if dist.is_initialized():
            dist.barrier()

        for name, block in transformer_blocks:
            args, kwargs = current_inputs
            outputs = yield ProcessRequest(name, block, args, kwargs)
            hidden_states = outputs
            current_inputs = ((hidden_states,), current_inputs[1])

    def generate_model_visit(self, model: torch.nn.Module,
                             transformer_blocks: Optional[List[Tuple[str, torch.nn.Module]]] = None,
                             ) -> Generator[ProcessRequest, Any, None]:
        return generated_decoder_layer_visit_func_with_keyword(model, keyword="streamblock")

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        pass

    def inference_dump_calib_data(self, dataset=None, inference_config: Any = None):
        stream = torch.npu.Stream()
        video_size = inference_config.video_size or tuple(self.model_args.video_size)

        for sample in tqdm(dataset, desc="Dump calib data by float model inference"):
            seed = inference_config.seed if inference_config.seed is not None else self.model_args.seed
            if seed is not None and seed >= 0:
                random.seed(seed)
                torch.manual_seed(seed)
                if hasattr(torch, "npu"):
                    torch.npu.manual_seed(seed)
                    torch.npu.manual_seed_all(seed)

            begin = time.time()
            self.hunyuan_video_sampler.predict(
                prompt=sample.text,
                height=video_size[0],
                width=video_size[1],
                video_length=inference_config.video_length or self.model_args.video_length,
                seed=seed,
                negative_prompt=inference_config.neg_prompt if inference_config.neg_prompt is not None else self.model_args.neg_prompt,
                infer_steps=inference_config.infer_steps or self.model_args.infer_steps,
                guidance_scale=inference_config.cfg_scale if inference_config.cfg_scale is not None else self.model_args.cfg_scale,
                num_videos_per_prompt=inference_config.num_videos or self.model_args.num_videos,
                flow_shift=inference_config.flow_shift if inference_config.flow_shift is not None else self.model_args.flow_shift,
                batch_size=inference_config.batch_size or self.model_args.batch_size,
                embedded_guidance_scale=(
                    inference_config.embedded_cfg_scale
                    if inference_config.embedded_cfg_scale is not None
                    else self.model_args.embedded_cfg_scale
                ),
            )
            stream.synchronize()
            end = time.time()
            logging.info(f"Generating video used time {end - begin: .4f}s")

    def quantization_context(self):
        from contextlib import contextmanager
        import torch.cuda.amp as amp

        @contextmanager
        def _ctx():
            @contextmanager
            def noop_no_sync():
                yield

            no_sync = getattr(self, 'no_sync', noop_no_sync)
            for name, module in self.transformer.named_modules():
                if 'blocks' not in name:
                    module.to('npu')
                else:
                    module.to('cpu')
            with amp.autocast(dtype=torch.bfloat16), torch.no_grad(), no_sync():
                yield

        return _ctx()

    def build_inference_config(self, raw_config: object) -> HunyuanVideoInferenceConfig:
        raw = raw_config or {}
        if not isinstance(raw, dict):
            raise SchemaValidateError(f"inference_config must be dict, got {type(raw)}")
        if "task" in raw:
            raise SchemaValidateError("inference_config must not contain task for hunyuan_video.")
        try:
            return self.HunyuanVideoInferenceConfig.model_validate(raw)
        except ValidationError as e:
            raise SchemaValidateError(f"invalid inference_config for {self.model_type}: {e}") from e

    def configure_runtime(self, inference_config: HunyuanVideoInferenceConfig) -> None:
        """
        将 InferenceConfig 合并进 hyvideo.config.parse_args 结果，并固定量化所需运行态。
        """
        override = inference_config.model_dump(exclude_none=True)
        base_args = self._parse_args_from_hyvideo(self._build_default_quant_cli())
        unknown_attrs = [key for key in override if not hasattr(base_args, key)]
        if unknown_attrs:
            raise SchemaValidateError(
                f"illegal config attributes: {unknown_attrs}. "
                f"supported config attributes: {sorted(vars(base_args).keys())}",
            )

        merged_args = vars(base_args).copy()
        merged_args.update(override)
        merged_args.update(self._fixed_quant_runtime_overrides())
        self._apply_model_paths(merged_args)

        self.model_args = self._parse_args_from_hyvideo(self._namespace_to_argv(merged_args))
        self._finalize_runtime_args(self.model_args)

    @staticmethod
    def _fixed_quant_runtime_overrides() -> Dict[str, Any]:
        """量化校准固定禁用 cache / 并行等推理加速特性。"""
        return {
            "ulysses_degree": 1,
            "ring_degree": 1,
            "vae_parallel": False,
            "use_cache": False,
            "use_cache_double": False,
            "use_attentioncache": False,
        }

    def _apply_model_paths(self, merged_args: Dict[str, Any]) -> None:
        model_base = str(self.model_path)
        merged_args["model_base"] = model_base
        merged_args["dit_weight"] = str(Path(model_base).joinpath(*DIT_WEIGHT_REL))
        merged_args["vae_path"] = str(Path(model_base).joinpath(*VAE_PATH_REL))
        merged_args["text_encoder_path"] = str(Path(model_base).joinpath(*TEXT_ENCODER_PATH_REL))
        merged_args["text_encoder_2_path"] = str(Path(model_base).joinpath(*TEXT_ENCODER_2_PATH_REL))

    def _build_default_quant_cli(self) -> List[str]:
        """构造传给 hyvideo.config.parse_args 的最小 argv（含占位 prompt）。"""
        model_base = str(self.model_path)
        return [
            "--model-base", model_base,
            "--prompt", PLACEHOLDER_PROMPT,
            "--dit-weight", str(Path(model_base).joinpath(*DIT_WEIGHT_REL)),
            "--vae-path", str(Path(model_base).joinpath(*VAE_PATH_REL)),
            "--text-encoder-path", str(Path(model_base).joinpath(*TEXT_ENCODER_PATH_REL)),
            "--text-encoder-2-path", str(Path(model_base).joinpath(*TEXT_ENCODER_2_PATH_REL)),
        ]

    @staticmethod
    def _namespace_to_argv(namespace_dict: Dict[str, Any]) -> List[str]:
        argv: List[str] = []
        for key, val in namespace_dict.items():
            if val is None:
                continue
            flag = "--" + key.replace("_", "-")
            if isinstance(val, bool):
                if val:
                    argv.append(flag)
                continue
            if isinstance(val, (list, tuple)):
                argv.append(flag)
                argv.extend(str(v) for v in val)
                continue
            argv.extend([flag, str(val)])
        return argv

    def _parse_args_from_hyvideo(self, cli_args: List[str]):
        from hyvideo.config import parse_args

        return parse_args(namespace=cli_args)

    def _check_import_dependency(self):
        try:
            import hyvideo
            from hyvideo.constants import PRECISION_TO_TYPE, C_SCALE, PROMPT_TEMPLATE_ENCODE, \
                PROMPT_TEMPLATE_ENCODE_VIDEO, NEGATIVE_PROMPT, PROMPT_TEMPLATE, PRECISIONS, \
                    NORMALIZATION_TYPE, ACTIVATION_TYPE, MODEL_BASE, DATA_TYPE, VAE_PATH, \
                        TEXT_ENCODER_PATH, TOKENIZER_PATH, TEXT_PROJECTION
            from hyvideo.modules.models import HUNYUAN_VIDEO_CONFIG
            from hyvideo.inference import HunyuanVideoSampler
            from hyvideo.utils.file_utils import save_videos_grid

        except ImportError as e:
        # Concise import error message
            raise ImportError(
                "Failed to import required components from hunyuanvideo. "
                "Please install the hunyuanvideo dependencies from the official source, "
                "make sure you can run the original floating-point inference successfully, "
                "and add the hunyuanvideo repository to the Python search path environment variable PYTHONPATH. "
                "e.g. export PYTHONPATH=/path/to/hunyuanvideo:$PYTHONPATH"
            ) from e

    def _finalize_runtime_args(self, args) -> None:
        """parse_args 之后的量化运行态收尾（不校验 prompt，prompt 来自 dataset）。"""
        models_root_path = Path(args.model_base)
        if not models_root_path.exists():
            raise SchemaValidateError(f"`model_base` not exists: {args.model_base}")
        args.task_config = TASK_CONFIG

        save_path = args.save_path if not args.save_path_suffix else f"{args.save_path}_{args.save_path_suffix}"
        os.makedirs(save_path, exist_ok=True)

        if args.infer_steps is None:
            args.infer_steps = 50
        if not isinstance(args.infer_steps, int):
            raise SchemaValidateError(
                f"infer_steps must be an integer, got {type(args.infer_steps).__name__}",
            )
        if args.infer_steps <= 0:
            raise SchemaValidateError("infer_steps must be greater than 0")

        if args.batch_size is None:
            args.batch_size = 1
        if not isinstance(args.batch_size, int):
            raise SchemaValidateError(
                f"batch_size must be an integer, got {type(args.batch_size).__name__}",
            )
        if args.batch_size <= 0:
            raise SchemaValidateError("batch_size must be greater than 0")

        if args.seed is None:
            args.seed = 0
        if args.seed < 0:
            args.seed = random.randint(0, sys.maxsize)

    def _setup_cache(self):
        # 设置Cache机制
        try:
            from mindiesd import CacheConfig, CacheAgent
        except ImportError as e:
            # Concise import error message
            raise ImportError(
                "Failed to import required components from mindiesd. "
            ) from e
        args = self.model_args
        if args.use_cache and len(self.transformer.single_blocks) > 0:
            # single
            config_single = CacheConfig(
                method="dit_block_cache",
                blocks_count=len(self.transformer.single_blocks),
                steps_count=args.infer_steps,
                step_start=args.cache_start_steps,
                step_interval=args.cache_interval,
                step_end=args.infer_steps - 1,
                block_start=args.single_block_start,
                block_end=args.single_block_end
            )
            cache_single = CacheAgent(config_single)
            self.transformer.cache_single = cache_single
        if args.use_cache_double and len(self.transformer.double_blocks) > 0:
            # double
            config_double = CacheConfig(
                method="dit_block_cache",
                blocks_count=len(self.transformer.double_blocks),
                steps_count=args.infer_steps,
                step_start=args.cache_start_steps,
                step_interval=args.cache_interval,
                step_end=args.infer_steps - 1,
                block_start=args.double_block_start,
                block_end=args.double_block_end
            )
            cache_dual = CacheAgent(config_double)
            self.transformer.cache_dual = cache_dual

        if args.use_attentioncache:
            if len(self.transformer.double_blocks) > 0:
                config_double = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(self.transformer.double_blocks),
                    steps_count=args.infer_steps,
                    step_start=args.start_step,
                    step_interval=args.attentioncache_interval,
                    step_end=args.end_step
                )
            if len(self.transformer.single_blocks) > 0:
                config_single = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(self.transformer.single_blocks),
                    steps_count=args.infer_steps,
                    step_start=args.start_step,
                    step_interval=args.attentioncache_interval,
                    step_end=args.end_step
                )
        else:
            if len(self.transformer.double_blocks) > 0:
                config_double = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(self.transformer.double_blocks),
                    steps_count=args.infer_steps
                )
            if len(self.transformer.single_blocks) > 0:
                config_single = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(self.transformer.single_blocks),
                    steps_count=args.infer_steps
                )
        if len(self.transformer.double_blocks) > 0:
            cache_double = CacheAgent(config_double)
            for block in self.transformer.double_blocks:
                block.cache = cache_double
        if len(self.transformer.single_blocks) > 0:
            cache_single = CacheAgent(config_single)
            for block in self.transformer.single_blocks:
                block.cache = cache_single

    def _load_pipeline(self):
        self._check_import_dependency()

        import hyvideo
        from hyvideo.inference import HunyuanVideoSampler

        args = self.model_args
        if args.ulysses_degree > 1 or args.ring_degree > 1:
            raise UnsupportedError("context parallel are not supported in non-distributed environments")
        if args.vae_parallel:
            raise UnsupportedError("vae parallel are not support in non-distributed environment")

        logging.info("load hunyuan_video models")
        models_root_path = Path(args.model_base)
        self.hunyuan_video_sampler = HunyuanVideoSampler.from_pretrained(models_root_path, args=args)
        self.transformer = self.hunyuan_video_sampler.pipeline.transformer
        self.pipeline = self.hunyuan_video_sampler.pipeline

    # ===== OnlineQuaRotInterface =====
    def get_online_rotation_configs(self, model: Optional[nn.Module] = None):
        """
        返回在线旋转配置，配置 q_rot 和 k_rot 为旋转矩阵替换。
        
        如果提供了 model，会在此方法中直接给 MMDoubleStreamBlock 和 MMSingleStreamBlock 挂载 q_rot 和 k_rot Identity 模块。
        
        Args:
            model: 可选的模型实例，如果提供，会在此方法中挂载 Identity 模块
        
        Returns:
            Dict[str, RotationConfig]: 模块名到旋转配置的映射
        """
        configs = {}
        
        # 如果提供了 model，直接挂载 Identity 模块
        if model is not None:
            for name, module in model.named_modules():
                module_type = module.__class__.__name__
                
                # 只处理目标模块类型
                if module_type not in ["MMDoubleStreamBlock", "MMSingleStreamBlock"]:
                    continue
                
                try:
                    # 创建并挂载 q_rot 和 k_rot Identity 模块
                    if not hasattr(module, 'q_rot'):
                        module.register_module('q_rot', nn.Identity())
                    if not hasattr(module, 'k_rot'):
                        module.register_module('k_rot', nn.Identity())
                    get_logger().debug(f"Registered q_rot and k_rot Identity modules for {name}")
                except Exception as e:
                    get_logger().warning(f"Failed to register rotation modules for {name}: {str(e)}")
        
        # 配置旋转，q_rot 和 k_rot 使用相同的随机数种子，确保生成相同的旋转矩阵
        shared_seed = 1234  # q_rot 和 k_rot 共享的随机数种子
        
        # 遍历模型找到所有目标模块并配置旋转
        target_model = model if model is not None else getattr(self, 'transformer', None)
        if target_model is None:
            get_logger().warning("No model provided and transformer not available, returning empty rotation configs")
            return configs
        
        # 获取全局 head_dim - 从 transformer 直接获取
        if not hasattr(target_model, 'hidden_size') or not hasattr(target_model, 'heads_num'):
            get_logger().warning("Could not determine head_dim from transformer, returning empty rotation configs")
            return configs
        
        head_dim = target_model.hidden_size // target_model.heads_num

        # 使用全局 head_dim 为所有目标模块配置旋转
        for name, module in target_model.named_modules():
            module_type = module.__class__.__name__
            
            # 只处理目标模块类型
            if module_type not in ["MMDoubleStreamBlock", "MMSingleStreamBlock"]:
                continue
            
            # 配置 q_rot
            q_rot_path = f"{name}.q_rot" if name else "q_rot"
            configs[q_rot_path] = OnlineQuaRotInterface.RotationConfig(
                rotation_type="replace",
                rotation_size=head_dim,
                rotation_mode=OnlineQuaRotInterface.QuaRotMode.HADAMARD,
                block_size=-1,
                seed=shared_seed,
                dtype=torch.bfloat16
            )
            
            # 配置 k_rot（使用相同的种子，确保与 q_rot 使用相同的旋转矩阵）
            k_rot_path = f"{name}.k_rot" if name else "k_rot"
            configs[k_rot_path] = OnlineQuaRotInterface.RotationConfig(
                rotation_type="replace",
                rotation_size=head_dim,
                rotation_mode=OnlineQuaRotInterface.QuaRotMode.HADAMARD,
                block_size=-1,
                seed=shared_seed,
                dtype=torch.bfloat16
            )
        
        return configs

    # ===== FA3QuantAdapterInterface =====
    def inject_fa3_placeholders(self, root_name: str, root_module: nn.Module, should_inject: Callable[[str], bool]) -> None:
        """为 HunyuanVideo 模型的 MMDoubleStreamBlock 和 MMSingleStreamBlock 安装 FA3 占位，并包裹 forward 调用这些占位。

        - 在每个目标模块下注入子模块：fa3_q, fa3_k, fa3_v
        - 包裹其 forward 方法，在计算 Q、K、V 并 cat 后，依次调用占位：
            q = self.fa3_q(q)
            k = self.fa3_k(k)
            v = self.fa3_v(v)
        """

        def _wrap_double_forward(module: nn.Module):
            """包裹 MMDoubleStreamBlock 的 forward 方法"""
            original_forward = module.forward
            
            # 动态导入必要的函数
            hyvideo_double_module = import_module(original_forward.__module__)
            modulate = hyvideo_double_module.modulate
            apply_gate = hyvideo_double_module.apply_gate
            rearrange = hyvideo_double_module.rearrange
            apply_rotary_emb = hyvideo_double_module.apply_rotary_emb
            attention = hyvideo_double_module.attention
            parallel_attention = hyvideo_double_module.parallel_attention

            def new_forward(
                    self,
                    img: torch.Tensor,
                    txt: torch.Tensor,
                    vec: torch.Tensor,
                    cu_seqlens_q: Optional[torch.Tensor] = None,
                    cu_seqlens_kv: Optional[torch.Tensor] = None,
                    max_seqlen_q: Optional[int] = None,
                    max_seqlen_kv: Optional[int] = None,
                    freqs_cis: tuple = None,
                ) -> Tuple[torch.Tensor, torch.Tensor]:
                # 从 vec 中提取 modulation 参数
                (
                    img_mod1_shift,
                    img_mod1_scale,
                    img_mod1_gate,
                    img_mod2_shift,
                    img_mod2_scale,
                    img_mod2_gate,
                ) = self.img_mod(vec).chunk(6, dim=-1)
                (
                    txt_mod1_shift,
                    txt_mod1_scale,
                    txt_mod1_gate,
                    txt_mod2_shift,
                    txt_mod2_scale,
                    txt_mod2_gate,
                ) = self.txt_mod(vec).chunk(6, dim=-1)
                # Prepare image for attention.
                img_modulated = self.img_norm1(img)
                img_modulated = modulate(
                    img_modulated, shift=img_mod1_shift, scale=img_mod1_scale
                )
                img_qkv = self.img_attn_qkv(img_modulated)
                img_q, img_k, img_v = rearrange(
                    img_qkv, "B L (K H D) -> K B L H D", K=3, H=self.heads_num
                )
                # Apply QK-Norm if needed
                img_q = self.img_attn_q_norm(img_q).to(img_v)
                img_k = self.img_attn_k_norm(img_k).to(img_v)

                # Apply RoPE if needed.
                if freqs_cis is not None:
                    img_qq, img_kk = apply_rotary_emb(img_q, img_k, freqs_cis, head_first=False)
                    if not (img_qq.shape == img_q.shape and img_kk.shape == img_k.shape):
                        raise ValueError(
                            f"Rotary embedding output shape mismatch. "
                            f"img_qq shape: {img_qq.shape}, img_q shape: {img_q.shape}, "
                            f"img_kk shape: {img_kk.shape}, img_k shape: {img_k.shape}"
                        )
                    img_q, img_k = img_qq, img_kk

                # Prepare txt for attention.
                txt_modulated = self.txt_norm1(txt)
                txt_modulated = modulate(
                    txt_modulated, shift=txt_mod1_shift, scale=txt_mod1_scale
                )
                txt_qkv = self.txt_attn_qkv(txt_modulated)
                txt_q, txt_k, txt_v = rearrange(
                    txt_qkv, "B L (K H D) -> K B L H D", K=3, H=self.heads_num
                )
                # Apply QK-Norm if needed.
                txt_q = self.txt_attn_q_norm(txt_q).to(txt_v)
                txt_k = self.txt_attn_k_norm(txt_k).to(txt_v)

                # Run actual attention.
                q = torch.cat((img_q, txt_q), dim=1)
                k = torch.cat((img_k, txt_k), dim=1)
                v = torch.cat((img_v, txt_v), dim=1)
                expected_cu_seqlens_q_length = 2 * img.shape[0] + 1
                if cu_seqlens_q.shape[0] != expected_cu_seqlens_q_length:
                    raise ValueError(
                        f"cu_seqlens_q shape mismatch: "
                        f"cu_seqlens_q.shape:{cu_seqlens_q.shape}, img.shape[0]:{img.shape[0]}"
                        f"expected first dimension length: {expected_cu_seqlens_q_length}"
                    )

                # ===== 应用在线旋转（在 FA3 量化之前）=====
                if hasattr(self, 'q_rot'):
                    q = self.q_rot(q)
                if hasattr(self, 'k_rot'):
                    k = self.k_rot(k)
                # ==========================================

                # ===== 插入 FA3 占位 =====
                if hasattr(self, 'fa3_q'):
                    q = self.fa3_q(q)
                if hasattr(self, 'fa3_k'):
                    k = self.fa3_k(k)
                if hasattr(self, 'fa3_v'):
                    v = self.fa3_v(v)
                # ========================

                # attention computation start
                if not self.hybrid_seq_parallel_attn:
                    attn = attention(
                        q,
                        k,
                        v,
                        mode="torch",
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_kv=cu_seqlens_kv,
                        max_seqlen_q=max_seqlen_q,
                        max_seqlen_kv=max_seqlen_kv,
                        batch_size=img_k.shape[0],
                    )
                else:
                    attn = parallel_attention(
                        self.hybrid_seq_parallel_attn,
                        q,
                        k,
                        v,
                        img_q_len=img_q.shape[1],
                        img_kv_len=img_k.shape[1],
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_kv=cu_seqlens_kv
                    )
                
                # attention computation end

                img_attn, txt_attn = attn[:, : img.shape[1]], attn[:, img.shape[1] :]

                # Calculate the img blocks.
                img = img + apply_gate(self.img_attn_proj(img_attn), gate=img_mod1_gate)
                img = img + apply_gate(
                    self.img_mlp(
                        modulate(
                            self.img_norm2(img), shift=img_mod2_shift, scale=img_mod2_scale
                        )
                    ),
                    gate=img_mod2_gate,
                )

                # Calculate the txt blocks.
                txt = txt + apply_gate(self.txt_attn_proj(txt_attn), gate=txt_mod1_gate)
                txt = txt + apply_gate(
                    self.txt_mlp(
                        modulate(
                            self.txt_norm2(txt), shift=txt_mod2_shift, scale=txt_mod2_scale
                        )
                    ),
                    gate=txt_mod2_gate,
                )

                return img, txt

            module.forward = new_forward.__get__(module, module.__class__)

        def _wrap_single_forward(module: nn.Module):
            """包裹 MMSingleStreamBlock 的 forward 方法"""
            original_forward = module.forward
            
            # 动态导入必要的函数
            hyvideo_single_module = import_module(original_forward.__module__)
            modulate = hyvideo_single_module.modulate
            apply_gate = hyvideo_single_module.apply_gate
            rearrange = hyvideo_single_module.rearrange
            apply_rotary_emb = hyvideo_single_module.apply_rotary_emb
            attention = hyvideo_single_module.attention
            parallel_attention = hyvideo_single_module.parallel_attention

            def new_forward(
                    self,
                    x: torch.Tensor,
                    vec: torch.Tensor,
                    txt_len: int,
                    cu_seqlens_q: Optional[torch.Tensor] = None,
                    cu_seqlens_kv: Optional[torch.Tensor] = None,
                    max_seqlen_q: Optional[int] = None,
                    max_seqlen_kv: Optional[int] = None,
                    freqs_cis: Tuple[torch.Tensor, torch.Tensor] = None,
                ) -> torch.Tensor:
                mod_shift, mod_scale, mod_gate = self.modulation(vec).chunk(3, dim=-1)
                x_mod = modulate(self.pre_norm(x), shift=mod_shift, scale=mod_scale)
                qkv, mlp = torch.split(
                    self.linear1(x_mod), [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1
                )
                
                q, k, v = rearrange(qkv, "B L (K H D) -> K B L H D", K=3, H=self.heads_num)

                # Apply QK-Norm if needed.
                q = self.q_norm(q).to(v)
                k = self.k_norm(k).to(v)

                # Apply RoPE if needed.
                if freqs_cis is not None:
                    img_q, txt_q = q[:, :-txt_len, :, :], q[:, -txt_len:, :, :]
                    img_k, txt_k = k[:, :-txt_len, :, :], k[:, -txt_len:, :, :]
                    img_qq, img_kk = apply_rotary_emb(img_q, img_k, freqs_cis, head_first=False)
                    if not (img_qq.shape == img_q.shape and img_kk.shape == img_k.shape):
                        raise ValueError(
                            f"Rotary embedding output shape mismatch. "
                            f"img_qq shape: {img_qq.shape}, img_q shape: {img_q.shape}, "
                            f"img_kk shape: {img_kk.shape}, img_k shape: {img_k.shape}"
                        )
                    img_q, img_k = img_qq, img_kk
                    q = torch.cat((img_q, txt_q), dim=1)
                    k = torch.cat((img_k, txt_k), dim=1)
                else:
                    # 如果 freqs_cis 为 None，需要计算 img_q_len 和 img_kv_len 用于 parallel_attention
                    img_q_len = q.shape[1] - txt_len
                    img_kv_len = k.shape[1] - txt_len

                # Compute attention.
                expected_cu_seqlens_q_length = 2 * x.shape[0] + 1
                if cu_seqlens_q.shape[0] != expected_cu_seqlens_q_length:
                    raise ValueError(
                        f"cu_seqlens_q shape mismatch. "
                        f"cu_seqlens_q.shape: {cu_seqlens_q.shape}, x.shape[0]: {x.shape[0]}, "
                        f"expected first dimension length: {expected_cu_seqlens_q_length}"
                    )

                # ===== 应用在线旋转（在 FA3 量化之前）=====
                if hasattr(self, 'q_rot'):
                    q = self.q_rot(q)
                if hasattr(self, 'k_rot'):
                    k = self.k_rot(k)
                # ==========================================

                # ===== 插入 FA3 占位 =====
                if hasattr(self, 'fa3_q'):
                    q = self.fa3_q(q)
                if hasattr(self, 'fa3_k'):
                    k = self.fa3_k(k)
                if hasattr(self, 'fa3_v'):
                    v = self.fa3_v(v)
                # ========================

                # attention computation start
                if not self.hybrid_seq_parallel_attn:
                    attn = attention(
                        q,
                        k,
                        v,
                        mode="torch",
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_kv=cu_seqlens_kv,
                        max_seqlen_q=max_seqlen_q,
                        max_seqlen_kv=max_seqlen_kv,
                        batch_size=x.shape[0],
                    )
                else:
                    # 如果 freqs_cis 不为 None，使用 img_q 和 img_k 的长度；否则使用计算出的长度
                    if freqs_cis is not None:
                        img_q_len_val = img_q.shape[1]
                        img_kv_len_val = img_k.shape[1]
                    else:
                        img_q_len_val = img_q_len
                        img_kv_len_val = img_kv_len
                    attn = parallel_attention(
                        self.hybrid_seq_parallel_attn,
                        q,
                        k,
                        v,
                        img_q_len=img_q_len_val,
                        img_kv_len=img_kv_len_val,
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_kv=cu_seqlens_kv
                    )
                # attention computation end

                # Compute activation in mlp stream, cat again and run second linear layer.
                output = self.linear2(torch.cat((attn, self.mlp_act(mlp)), 2))
                return x + apply_gate(output, gate=mod_gate)

            module.forward = new_forward.__get__(module, module.__class__)

        # 遍历并注入占位符
        for name, module in root_module.named_modules():
            module_type = module.__class__.__name__
            
            # 检查是否是目标模块类型
            if module_type not in ["MMDoubleStreamBlock", "MMSingleStreamBlock"]:
                continue
            
            full_name = f"{root_name}.{name}" if root_name else name
            if not should_inject(full_name):
                continue
            if name == "":
                prefix = ""
            else:
                prefix = f"{name}."
            # 为该模块注入占位符
            root_module.set_submodule(f"{prefix}fa3_q", FA3QuantPlaceHolder(ratio=0.9999))
            root_module.set_submodule(f"{prefix}fa3_k", FA3QuantPlaceHolder(ratio=0.9999))
            root_module.set_submodule(f"{prefix}fa3_v", FA3QuantPlaceHolder(ratio=1.0))
            
            # 包裹对应的 forward 方法
            if module_type == "MMDoubleStreamBlock":
                _wrap_double_forward(module)
            elif module_type == "MMSingleStreamBlock":
                _wrap_single_forward(module)
            
            get_logger().info(f"Injected FA3 placeholders for {full_name}")