#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from typing import Any, List

import torch.distributed as dist
from torch import nn


import msmodelslim.ir as qir
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.format.interface import IFormat, QuantFormatConfig
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.logging import get_logger

def validate_auto_saver_processor_config_list(v: Any) -> List[QuantFormatConfig]:
    """
    将 YAML spec.save 列表解析为具体的 QuantFormatConfig 子类列表。

    - dict: 通过 processor.save.registry.parse_save_config 按 type 解析
    - QuantFormatConfig: 直接接受
    """
    if isinstance(v, list):
        validated: List[QuantFormatConfig] = []
        for item in v:
            if isinstance(item, dict):
                from .registry import parse_save_config

                validated.append(parse_save_config(item))
            elif isinstance(item, QuantFormatConfig):
                validated.append(item)
            else:
                raise ValueError(f"Invalid config item type: {type(item)}")
        return validated
    raise ValueError("Expected a list of QuantFormatConfig or dict")



def _convert_hookir_to_wrapper(module: nn.Module) -> None:
    """
    将模块中的HookIR转换为Wrapper

    Args:
        module: 要处理的模块
    """
    for name, sub_module in module.named_modules():
        if hasattr(sub_module, "_forward_pre_hooks"):
            for hook in sub_module._forward_pre_hooks.values():
                if isinstance(hook, qir.HookIR):
                    wrapper = hook.wrapper_module(sub_module)
                    module.set_submodule(name, wrapper)
                    get_logger().info(f"Converted {type(hook)} to wrapper for module: {name}")


class QuantSaveProcessor(AutoSessionProcessor):
    """
    统一保存会话处理器：目录准备、HookIR 转换、遍历与生命周期；
    """

    def __init__(self, model: nn.Module, config: Any, adapter: object, **kwargs: Any):
        super().__init__(model)
        from .registry import create_quant_format

        self._format: IFormat = create_quant_format(model, config, adapter, **kwargs)

    def support_distributed(self) -> bool:
        return self._format.support_distributed()

    def is_data_free(self) -> bool:
        return True

    def need_kv_cache(self):
        return self._format.need_kv_cache()

    def pre_run(self) -> None:
        pass

    def preprocess(self, request: BatchProcessRequest) -> None:
        self._format.preprocess(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        prefix, module = request.name, request.module
        _convert_hookir_to_wrapper(module)
        for name, sub_module in module.named_modules(memo=self._format.processed_modules, prefix=prefix):
            self._format.dispatch_maybe_wrapper_ir(name, sub_module)
        self._format.postprocess(request)

    def post_run(self) -> None:
        try:
            _convert_hookir_to_wrapper(self.model)
            for name, sub_module in self.model.named_modules(memo=self._format.processed_modules):
                self._format.dispatch_maybe_wrapper_ir(name, sub_module)
            # 与旧版「各格式 Saver 可自带 post_run」对齐：若 QuantFormat 子类显式定义 post_run，
            # 则由格式类收束浮点兜底、merge、finalize 等顺序（如 MindIE）。
            fmt_cls = type(self._format)
            if "post_run" in fmt_cls.__dict__:
                self._format.post_run()
            else:
                self._format.finalize_export_outputs()
                if self._format.support_distributed() and dist.is_available() and dist.is_initialized():
                    self._format.merge_ranks()
                    self._format.post_merge_finalize()
        except Exception:
            get_logger().exception("FormatSaveProcessor.post_run failed")
            raise


FormatSaveProcessor = QuantSaveProcessor

__all__ = [
    "QuantSaveProcessor",
    "_convert_hookir_to_wrapper",
    "validate_auto_saver_processor_config_list",
]
