#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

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
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Set, Literal

from pydantic import BaseModel
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest


class QuantFormatConfig(BaseModel):
    """Quantized save-format config base class; subclasses differentiate specific quantized save formats via ``type``."""

    type: Literal["_auto_save"] = "_auto_save"


class IFormat(ABC):
    config: Any
    processed_modules: Set[nn.Module]

    @abstractmethod
    def support_distributed(self) -> bool:
        ...

    def preprocess(self, request: BatchProcessRequest) -> None:
        if self.support_distributed() and type(self).preprocess is IFormat.preprocess:
            raise NotImplementedError(
                f"{type(self).__name__} must implement preprocess() when support_distributed() is True"
            )
        pass

    
    def postprocess(self, request: BatchProcessRequest) -> None:
        if self.support_distributed() and type(self).postprocess is IFormat.postprocess:
            raise NotImplementedError(
                f"{type(self).__name__} must implement postprocess() when support_distributed() is True"
            )
        pass

    @abstractmethod
    def post_run(self, model: nn.Module) -> None:
        ...
