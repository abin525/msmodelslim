# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Generator, List
from FLUX2dev import Flux2Pipeline

import torch
from torch import nn, distributed as dist
from tqdm import tqdm

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.common.layer_wise_forward import TransformersForwardBreak, \
    generated_decoder_layer_visit_func_with_keyword
from msmodelslim.utils.cache import to_device
from msmodelslim.utils.exception import InvalidModelError, SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import logger_setter
from ..interface_hub import MultimodalSDPipelineInterface


@logger_setter()
class Flux2Adapter(BaseModelAdapter,
                   MultimodalSDPipelineInterface,
                   ):
    def __init__(self,
                 model_type: str,
                 model_path: Path,
                 trust_remote_code: bool = False):
        super().__init__(model_type, model_path, trust_remote_code)
        self.pipeline = None
        self.transformer = None
        self.model_args = None

        self._get_default_model_args()

    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return 'flux2'

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> Generator[Any, None, None]:
        return dataset

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        return {'': self.transformer}

    def generate_model_forward(self, model: torch.nn.Module,
                               inputs: Any,
                               ) -> Generator[ProcessRequest, Any, None]:          
        transformer_blocks = [
            (name, module)
            for name, module in model.named_modules()
            if "transformerblock" in module.__class__.__name__.lower()
        ]

        # 存储第一个transformer block的输入
        first_block_input = None

        def break_hook(module: nn.Module, hook_args: Tuple[Any, ...], hook_kwargs: Dict[str, Any]):
            nonlocal first_block_input
            first_block_input = (hook_args, hook_kwargs,)
            raise TransformersForwardBreak()

        hooks = [transformer_blocks[0][1].register_forward_pre_hook(break_hook, with_kwargs=True)]

        # 执行一次前向传播以获取输入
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

        # 循环处理每个transformer block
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
        return generated_decoder_layer_visit_func_with_keyword(model, keyword="transformerblock")

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        pass

    def run_calib_inference(self):
        """运行校准推理"""
        stream = torch.npu.Stream()
        args = self.model_args

        # Start sampling
        for _ in tqdm(range(1), desc='Dump calib data by float model inference'):
            # set seed
            torch.manual_seed(args.seed)
            torch.npu.manual_seed(args.seed)
            torch.npu.manual_seed_all(args.seed)
            generator = torch.Generator("cpu").manual_seed(args.seed)
            
            begin = time.time()          
            image = self.flux2(
                prompt=args.prompt, 
                height=args.height,
                width=args.width,
                num_inference_steps=args.infer_steps, 
                num_images_per_prompt=1,
                guidance_scale=args.guidance_scale,
                generator=generator
                ).images[0]
            stream.synchronize()
            end = time.time()
            logging.info(f"Generating video used time {end - begin: .4f}s")
        
        # Removes all hooks that were added when using enable_sequential_cpu_offload
        self.flux2.remove_all_hooks()

    def apply_quantization(self, process_model_func):
        from contextlib import contextmanager
        import torch.cuda.amp as amp

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self, 'no_sync', noop_no_sync)

        with amp.autocast(dtype=torch.bfloat16), torch.no_grad(), no_sync():
            process_model_func()


    def _get_parser(self) -> Dict[str, Any]:
        """Get default parameter configuration, integrating wan config parameters"""

        # Create argument parser and add all necessary configurations
        parser = argparse.ArgumentParser(
            description="Generate a image from a text prompt or image using FLUX.2-dev"
        )
        parser.add_argument("--model_path", type=str, default="/data/weights/FLUX.2-dev", help="Path to the flux model directory")
        parser.add_argument("--save_path", type=str, default="./res", help="ouput image path")
        parser.add_argument("--device_id", type=int, default=0, help="NPU device id")
        parser.add_argument("--device", choices=["npu", "cpu"], default="npu", help="NPU")
        parser.add_argument("--prompt", type=str, default="A cat holding a sign that says hello world", help="input prompt demo")
        parser.add_argument("--prompt_path", type=str, default="./prompts.txt", help="input prompt text path")
        parser.add_argument("--prompt_type", choices=["plain", "parti", "hpsv2"], default="plain", help="specify infer prompt type")
        parser.add_argument("--num_images_per_prompt", type=int, default=1, help="specify image number every prompt generate")
        parser.add_argument("--max_num_prompt", type=int, default=0, help="limit the prompt number[0 indicates no limit]")
        parser.add_argument("--info_file_save_path", type=str, default="./image_info.json", help="path to save image info")
        parser.add_argument("--width", type=int, default=1024, help='Image size width')
        parser.add_argument("--height", type=int, default=1024, help='Image size height')  
        parser.add_argument("--infer_steps", type=int, default=50, help="Inference steps") 
        parser.add_argument("--seed", type=int, default=42, help="A seed for all the prompts")
        parser.add_argument("--guidance_scale", type=float, default=2.5, help="guidance scale")
        parser.add_argument("--use_cache", action="store_true", help="turn on dit cache or not")
        parser.add_argument("--batch_size", type=int, default=1, help="prompt batch size")
        parser.add_argument("--device_type", choices=["A2-32g", "A2-64g"], default="A2-64g", help="specify device type")
        parser.add_argument("--data_type", choices=["bfloat16", "float16", "float32"], default="bfloat16", help="specify infer prompt type")
        return parser

    def _get_default_model_args(self):

        parser = self._get_parser()
        args = parser.parse_args([])
        self.model_args = args

    def load_pipeline(self):
        self._load_pipeline()

    def set_model_args(self, override_model_config: object):
        """
        将 override_model_config 的属性更新到 model_args
        :param override_model_config: 来自 YAML 的配置对象
        """
        # 模型路径
        self.model_args.model_path = self.model_path

        missing_attrs = []
        for key in override_model_config.keys():
            if not hasattr(self.model_args, key):
                missing_attrs.append(key)

        if missing_attrs:
            available = [a for a in dir(self.model_args)]
            raise SchemaValidateError(
                f"illegal config attributes: {missing_attrs}. \n"
                f"supported config attributes: {available}"
            )

        # 执行更新
        for key in override_model_config.keys():
            setattr(self.model_args, key, override_model_config[key])

        # 验证参数配置
        # self._validate_args(self.model_args)

        parser = self._get_parser()
        # 1. 把 Namespace 还原为等价的命令行参数
        argv = []
        for key, val in vars(self.model_args).items():
            if val is None:  # 允许 None 的参数直接跳过
                continue
            # flag 型（bool/存根）特殊处理
            if key == "offload_model":  # 专门处理 offload_model，让它带值
                argv.extend(["--offload_model", str(val).lower()])
            elif isinstance(val, bool):
                if val:  # True -> --flag
                    argv.append(f"--{key}")
                # False 时忽略
            else:
                argv.extend([f"--{key}", str(val)])

        # 2. 重新解析，得到经过校验/类型转换的新 Namespace
        self.model_args = parser.parse_args(argv)
        self.model_args.task_config = 'flux2'

    def _load_pipeline(self):
        args = self.model_args

        logging.info("Creating FLUX.2-dev pipeline.")
        self.flux2 = Flux2Pipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
        self.flux2.enable_sequential_cpu_offload(device="npu")

        self.transformer = self.flux2.transformer