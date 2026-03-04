#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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

from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Optional, Union, Generator

import torch

@dataclass
class IntermediateValue:
    value: Union[torch.Tensor, "IntermediateValue", Any]
    device: Optional[torch.device]

IntermediateValues = dict[str, IntermediateValue]

class IntermediateCache:
    
    batch_intermediates: list[IntermediateValues]
    offload_device: Optional[torch.device]
    
    def __init__(self, offload_device: Optional[torch.device] = None):
        self.batch_intermediates = []
        self.offload_device = offload_device
    
    def fetch(
        self,
        batch_index: int,
        input_names: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        intermediates = self.batch_intermediates[batch_index]
        return {
            key: self._onload_value(subgraph_input)
            for key, subgraph_input in intermediates.items()
            if input_names is None or key in input_names
        }
    
    def update(
        self,
        batch_index: int,
        values: dict[str, Any],
    ):
        device = self.offload_device
        intermediates = {
            key: self._offload_value(value, offload_device=device)
            for key, value in values.items()
        }
        self.batch_intermediates[batch_index].update(intermediates)
    
    def append(self, values: dict[str, Any]):
        batch_index = len(self.batch_intermediates)
        self.batch_intermediates.append({})
        self.update(batch_index, values)
    
    def iter(self, input_names: Optional[list[str]] = None) -> Generator[Any, None, None]:
        for batch_index in range(len(self.batch_intermediates)):
            yield self.fetch(batch_index, input_names)
    
    def __iter__(self) -> Generator[Any, None, None]:
        yield from self.iter()
    
    def __len__(self) -> int:
        return len(self.batch_intermediates)

    @classmethod
    def _onload_value(cls, intermediate: IntermediateValue) -> Any:
        value = intermediate.value
        device = intermediate.device
        
        match value:
            case torch.Tensor():
                return value.to(device) if device else value
            case list():
                return [cls._onload_value(v) for v in value]
            case tuple():
                return tuple(cls._onload_value(v) for v in value)
            case dict():
                return {k: cls._onload_value(v) for k, v in value.items()}
            case _ if is_dataclass(value):
                for field in fields(value):
                    v = getattr(value, field.name)
                    setattr(value, field.name, cls._onload_value(v))
                return value
            case _:
                return value
    
    @classmethod
    def _offload_value(cls, value: Any, offload_device: Optional[torch.device] = None, onload_device: Optional[torch.device] = None) -> IntermediateValue:
        kwargs = {"offload_device": offload_device, "onload_device": onload_device}
        match value:
            case torch.Tensor():
                device = onload_device if onload_device else value.device
                if offload_device:
                    value = value.to(offload_device)
                return IntermediateValue(value=value, device=device)
            case list():
                value = [cls._offload_value(v, **kwargs) for v in value]
                return IntermediateValue(value=value, device=None)
            case tuple():
                value = tuple(cls._offload_value(v, **kwargs) for v in value)
                return IntermediateValue(value=value, device=None)
            case dict():
                value = {k: cls._offload_value(v, **kwargs) for k, v in value.items()}
                return IntermediateValue(value=value, device=None)
            case _ if is_dataclass(value):
                for field in fields(value):
                    v = getattr(value, field.name)
                    setattr(value, field.name, cls._offload_value(v, **kwargs))
                return IntermediateValue(value=value, device=None)
            case _:
                return IntermediateValue(value=value, device=None)