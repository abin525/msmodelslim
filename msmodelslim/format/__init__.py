#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""量化保存格式导出。"""

__all__ = [
    "CompressedTensorsConfig",
    "CompressedTensorsSaver",
    "CompressedTensorsQuantFormatConfig",
    "CompressedTensorsQuantFormat",
    "QuantFormatConfig",
    "QuantFormat",
    "QuantFormatBase",
]

from .quant_format import QuantFormat
from .compressed_tensors_format.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsSaver,
    CompressedTensorsQuantFormatConfig,
    CompressedTensorsQuantFormat,
)
from .interface import QuantFormatConfig

QuantFormatBase = QuantFormat
