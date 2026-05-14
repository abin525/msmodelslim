#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import copy
import os
import re
from enum import Enum, unique
from typing import Any, Dict, List, Literal

import torch
from pydantic import Field
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QDType, QParam, QScope, QScheme
from msmodelslim.format.interface import QuantFormatConfig
from msmodelslim.format.quant_format import QuantFormat
from msmodelslim.format.io_operation_infra import IOOperationInfra
from msmodelslim.infra.io.io_operation import DefaultIOOperation
from msmodelslim.model import IModel
from msmodelslim.utils.logging import logger


class AscendV1QuantFormatConfig(QuantFormatConfig):
    type: Literal["ascendv1_saver"] = "ascendv1_saver"
    part_file_size: int = 4

# todo： 混合量化
# todo：支持回退，指定层名量化
class AscendV1QuantFormat(QuantFormat):
    def __init__(
        self,
        model: nn.Module,
        config: AscendV1QuantFormatConfig,
        adapter: object,
        **kwargs: Dict[str, Any],
    ):
        super().__init__(model, config, adapter, **kwargs)
        self.config = config
        self.adapter: IModel = adapter
        self.io_operation: IOOperationInfra = DefaultIOOperation()
        self.save_directory = self.config.save_directory
        self._config_groups: Dict[str, Any] = {}
        self.safetensors_writer = self.io_operation.get_safetensors_writer(config)


__all__ = [
    "AscendV1QuantFormatConfig",
    "AscendV1QuantFormat",
]
