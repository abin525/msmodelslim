#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from .processor import (
    FormatSaveProcessor,
    QuantSaveProcessor,
    _convert_hookir_to_wrapper,
    validate_auto_saver_processor_config_list,
)
from .registry import (
    bind_quant_save_processor,
    create_quant_format,
    register_quant_format,
)

# 注入 format 包注册的保存实现并完成 QABCRegistry 绑定（唯一跨包入口）
import msmodelslim.format.registry  # noqa: E402, F401

__all__ = [
    "FormatSaveProcessor",
    "QuantSaveProcessor",
    "_convert_hookir_to_wrapper",
    "validate_auto_saver_processor_config_list",
    "register_quant_format",
    "create_quant_format",
    "bind_quant_save_processor",
]
