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
    type: Literal['_auto_save'] = "_auto_save"

    @abstractmethod
    def set_save_directory(self, save_directory):
        pass


class IFormat(ABC):
    config: Any
    processed_modules: Set[nn.Module]

    @abstractmethod
    def support_distributed(self) -> bool:
        ...

    @abstractmethod
    def preprocess(self, request: BatchProcessRequest) -> None:
        ...

    @abstractmethod
    def postprocess(self, request: BatchProcessRequest) -> None:
        ...

    @abstractmethod
    def dispatch_maybe_wrapper_ir(self, prefix: str, module: nn.Module) -> None:
        ...

    @abstractmethod
    def finalize_export_outputs(self) -> None:
        ...

    @abstractmethod
    def merge_ranks(self) -> None:
        ...

    @abstractmethod
    def post_merge_finalize(self) -> None:
        ...
