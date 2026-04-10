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

import argparse
import os
from pathlib import Path
from typing import Dict, Any, Generator, Tuple, Optional, Callable
from importlib import import_module

import torch
from torch import nn, distributed as dist
from tqdm import tqdm

from msmodelslim.core.const import DeviceType
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.common.layer_wise_forward import (
    TransformersForwardBreak,
    generated_decoder_layer_visit_func_with_keyword,
)
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import get_valid_read_path
from msmodelslim.utils.cache import to_device
from msmodelslim.utils.exception import InvalidModelError, SchemaValidateError
from ..interface_hub import (
    ModelInfoInterface,
    MultimodalSDPipelineInterface
)

#-----------------------------------------------------------------------
TRANSFORMER_BLOCK_KEYWORD = "decoderlayer"

@logger_setter()
class HunyuanImage3ModelAdapter(
    BaseModelAdapter,
    ModelInfoInterface,
    MultimodalSDPipelineInterface,
):
    def __init__(
        self,
        model_type: str,
        model_path: Path,
        trust_remote_code: bool = False,
    ):
        super().__init__(model_type, model_path, trust_remote_code)
        self.pipeline = None
        self.model = None
        self.transformer = None
        self.model_args = None
        self._get_default_model_args()

    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return "hunyuan_image3"

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> Generator[Any, None, None]:
        return dataset

    def init_model(self, device: DeviceType = DeviceType.CPU) -> Dict[str, nn.Module]:
        return {"": self.transformer}

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        transformer_blocks = [
            (name, module)
            for name, module in model.named_modules()
            if TRANSFORMER_BLOCK_KEYWORD in module.__class__.__name__.lower()
        ]

        if not transformer_blocks:
            raise InvalidModelError(
                f"No module with '{TRANSFORMER_BLOCK_KEYWORD}' in class name found in transformer.",
                action="Check that the model is HunyuanImage3Model.",
            )

        first_block_input = None

        def break_hook(
            module: nn.Module,
            hook_args: Tuple[Any, ...],
            hook_kwargs: Dict[str, Any],
        ):
            nonlocal first_block_input
            first_block_input = (hook_args, hook_kwargs)
            raise TransformersForwardBreak()

        hooks = [transformer_blocks[0][1].register_forward_pre_hook(break_hook, with_kwargs=True)]

        try:
            if isinstance(inputs, (list, tuple)):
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
            for h in hooks:
                h.remove()

        if first_block_input is None:
            raise InvalidModelError(
                "Could not capture first block input.",
                action="Check model and calibration input.",
            )

        first_block_input = to_device(first_block_input, "cpu")
        current_inputs = first_block_input

        if dist.is_initialized():
            dist.barrier()

        for name, block in transformer_blocks:
            args, kwargs = current_inputs
            outputs = yield ProcessRequest(name, block, args, kwargs)
            hidden_states = outputs[0]
            current_inputs = ((hidden_states,), current_inputs[1])

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        return generated_decoder_layer_visit_func_with_keyword(model, keyword=TRANSFORMER_BLOCK_KEYWORD)

    def run_calib_inference(self) -> None:
        """当前不做推理校准。若需启用校准，请在 model_config 中提供 img_paths、prompt_file，并在此方法内实现一次 pipeline 前向以 dump 校准数据。"""
        pass

    def apply_quantization(self, process_model_func) -> None:
        from contextlib import contextmanager
        import torch.cuda.amp as amp

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self, 'no_sync', noop_no_sync)
        with amp.autocast(dtype=torch.bfloat16), torch.no_grad(), no_sync():
            process_model_func()

    def load_pipeline(self) -> None:
        self._load_pipeline()

    def set_model_args(self, override_model_config: object) -> None:
        self.model_args.model_path = str(self.model_path)
        missing = [k for k in override_model_config if not hasattr(self.model_args, k)]
        if missing:
            raise SchemaValidateError(
                f"Invalid config attributes: {missing}. "
                f"Supported: {[a for a in dir(self.model_args) if not a.startswith('_')]}"
            )
        for key in override_model_config:
            setattr(self.model_args, key, override_model_config[key])
        parser = self._get_parser()
        argv = []
        for key, val in vars(self.model_args).items():
            if val is None:
                continue
            if isinstance(val, bool):
                if val:
                    argv.append(f"--{key}")
            else:
                argv.extend([f"--{key}", str(val)])
        self.model_args = parser.parse_args(argv)
        self._validate_args(self.model_args)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        pass

    def _load_pipeline(self) -> None:
        self.model_path = get_valid_read_path(
            str(self.model_path), is_dir=True, check_user_stat=True
        )
        model_path_str = str(self.model_path)

        from transformers import AutoModelForCausalLM

        kwargs = dict(
            attn_implementation="sdpa",     # Use "flash_attention_2" if FlashAttention is installed
            trust_remote_code=True,
            torch_dtype="auto",
            device_map="auto",
            max_memory={0: "50GiB"},
            moe_impl="eager",   # Use "flashinfer" if FlashInfer is installed
        )

        self.model = AutoModelForCausalLM.from_pretrained(model_path_str, **kwargs)
        self.model.load_tokenizer(model_path_str)
        self.transformer = self.model.model

    def _get_default_model_args(self) -> None:
        parser = self._get_parser()
        self.model_args = parser.parse_args([])

    def _get_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="使用 HunyuanImage3 模型生成图像"
        )
        return parser

    def _validate_args(self, args: Any) -> None:
        pass
