#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from __future__ import annotations

from typing import ClassVar, Tuple, Type

from msmodelslim.format.ascendV1_format.ascendV1 import (
    AscendV1QuantFormat,
    AscendV1QuantFormatConfig,
)
from msmodelslim.format.base import QuantFormatConfig
from msmodelslim.format.compressed_tensors_format.compressed_tensors import (
    CompressedTensorsQuantFormat,
    CompressedTensorsQuantFormatConfig,
)
from msmodelslim.format.interface import IFormat
from msmodelslim.format.mindie_format.mindie import MindIEQuantFormat, MindIEQuantFormatConfig
from msmodelslim.processor.save.registry import register_quant_format


class QuantFormatFactory:
    BUILTIN_BINDINGS: ClassVar[
        Tuple[Tuple[Type[QuantFormatConfig], Type[IFormat]], ...]
    ] = (
        (CompressedTensorsQuantFormatConfig, CompressedTensorsQuantFormat),
        (MindIEQuantFormatConfig, MindIEQuantFormat),
        (AscendV1QuantFormatConfig, AscendV1QuantFormat),
    )

    @classmethod
    def install(cls) -> None:
        for config_cls, format_cls in cls.BUILTIN_BINDINGS:
            register_quant_format(config_cls, format_cls)


QuantFormatFactory.install()

__all__ = [
    "QuantFormatFactory",
]
