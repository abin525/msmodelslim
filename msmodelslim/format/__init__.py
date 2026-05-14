#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""量化保存格式导出。"""

from __future__ import annotations

from typing import Any

from .interface import QuantFormatConfig
from .quant_format import QuantFormat

QuantFormatBase = QuantFormat

__all__ = [
    "CompressedTensorsQuantFormatConfig",
    "CompressedTensorsQuantFormat",
    "AscendV1QuantFormatConfig",
    "AscendV1QuantFormat",
    "MindIEQuantFormatConfig",
    "MindIEQuantFormat",
    "QuantFormatConfig",
    "QuantFormat",
    "QuantFormatBase",
]


def __getattr__(name: str) -> Any:
    """惰性导出 compressed tensors，避免与 ``infra.export`` / ``QuantFormat`` 形成导入环。"""
    if name == "CompressedTensorsQuantFormat":
        from msmodelslim.format.compressed_tensors_format.compressed_tensors import CompressedTensorsQuantFormat

        return CompressedTensorsQuantFormat
    if name == "CompressedTensorsQuantFormatConfig":
        from msmodelslim.format.compressed_tensors_format.compressed_tensors import CompressedTensorsQuantFormatConfig

        return CompressedTensorsQuantFormatConfig

    if name == "AscendV1QuantFormat":
        from msmodelslim.format.ascendV1_format.ascendV1 import AscendV1QuantFormat

        return AscendV1QuantFormat
    if name == "AscendV1QuantFormatConfig":
        from msmodelslim.format.ascendV1_format.ascendV1 import AscendV1QuantFormatConfig

        return AscendV1QuantFormatConfig
        
    if name == "MindIEQuantFormat":
        from msmodelslim.format.mindie_format.mindie import MindIEQuantFormat

        return MindIEQuantFormat
    if name == "MindIEQuantFormatConfig":
        from msmodelslim.format.mindie_format.mindie import MindIEQuantFormatConfig

        return MindIEQuantFormatConfig
        
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")