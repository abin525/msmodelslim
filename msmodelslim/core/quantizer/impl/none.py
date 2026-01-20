#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import torch

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QABCRegistry, QScheme, QParam
from msmodelslim.utils.logging import logger_setter
from ..base import AutoActQuantizer, QConfig

@QABCRegistry.multi_register(
    dispatch_key=[
        (qir.float_per_tensor_sym, "none")
    ],
    abc_type=AutoActQuantizer
)
@logger_setter()
class ActPerTensorNone(AutoActQuantizer):

    def __init__(self, config: QConfig):
        super().__init__()
        self.config = config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def get_q_param(self) -> QParam:
        return QParam(
        scheme=QScheme(
            dtype=self.config.dtype,
            scope=self.config.scope,
            symmetric=self.config.symmetric,
        ),
        ext={
            "scale": 1.0,
            "offset": 0
        }
    )