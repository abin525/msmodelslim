#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from typing import Any, Literal, List
from typing_extensions import Annotated
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.format.interface import IFormat, QuantFormatConfig
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.ir.qal import QABCRegistry
from pydantic import Field, SerializeAsAny, field_validator, BeforeValidator


class QuantSaveProcessorConfig(AutoProcessorConfig):
    type: Literal["saver"] = "saver"
    format: SerializeAsAny[QuantFormatConfig]
    save_directory: str = Field(default="", exclude=True)

    @field_validator("format", mode="before")
    @classmethod
    def _format_via_parse_save_config(cls, v: Any) -> Any:
        if isinstance(v, dict):
            from msmodelslim.processor.save.registry import parse_save_config
            return parse_save_config(v)
        raise TypeError(
            "QuantSaveProcessorConfig.format must be a dict with registered ``type`` "
            f"or a concrete QuantFormatConfig subclass instance, got {type(v)!r}"
        )

    def set_save_directory(self, save_directory: str):
        self.save_directory = str(save_directory)


def validate_quant_save_processor_config_list(v: Any) -> List[Any]:
    if isinstance(v, list):
        validated_configs = []
        for item in v:
            if isinstance(item, dict):
                validated_configs.append(QuantSaveProcessorConfig.model_validate(item))
            elif isinstance(item, QuantSaveProcessorConfig):
                validated_configs.append(item)
            else:
                raise ValueError(f"Invalid config item type: {type(item)}")
        if not isinstance(validated_configs[-1], QuantSaveProcessorConfig):
            raise TypeError("The quant format config you provide is not a quant format config")
        return validated_configs
    raise ValueError("Expected a list of QuantFormatConfig or dict")


QuantSaveProcessorConfigList = Annotated[
    List[SerializeAsAny[QuantSaveProcessorConfig]],
    BeforeValidator(validate_quant_save_processor_config_list),
]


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


@QABCRegistry.register(dispatch_key=QuantSaveProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.save")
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

            self._format.post_run(self.model)
        except Exception:
            get_logger().exception("QuantSaveProcessor.post_run failed")
            raise


__all__ = [
    "QuantSaveProcessor",
    "QuantSaveProcessorConfig",
    "_convert_hookir_to_wrapper",
]
