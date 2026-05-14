#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
保存格式装配模块（唯一跨包绑定点）。

- 负责将各 FormatConfigBase 子类与 QuantFormat(IFormat) 实现类注册到 processor.save.registry；
- 负责把 QuantSaveProcessor/FormatSaveProcessor 绑定到 QABCRegistry；
- 不包含任何保存流程编排逻辑（编排在 processor/save）。
"""

from msmodelslim.format.compressed_tensors_format.compressed_tensors import (
    CompressedTensorsQuantFormatConfig,
    CompressedTensorsQuantFormat
)
from msmodelslim.format.mindie_format.mindie import (
    MindIEQuantFormatConfig,
    MindIEQuantFormat
)
from msmodelslim.format.ascendV1_format.ascendV1 import (
    AscendV1QuantFormatConfig,
    AscendV1QuantFormat
)
from msmodelslim.processor.save.processor import QuantSaveProcessor
from msmodelslim.processor.save.registry import bind_quant_save_processor, register_quant_format


def _register() -> None:
    register_quant_format(CompressedTensorsQuantFormatConfig, CompressedTensorsQuantFormat)
    register_quant_format(MindIEQuantFormatConfig, MindIEQuantFormat)
    register_quant_format(AscendV1QuantFormatConfig, AscendV1QuantFormat)
    #bind_quant_save_processor(QuantSaveProcessor)


_register()

__all__: list[str] = []

