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

from typing import Any, Literal

import torch
from torch import nn

from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.utils.logging import get_logger


class PassConfig(AutoProcessorConfig):
    type: Literal['pass'] = 'pass'


@QABCRegistry.register(dispatch_key=PassConfig, abc_class=AutoSessionProcessor)
class PassProcessor(AutoSessionProcessor):
    def __init__(self, model: nn.Module, config: PassConfig, adapter: Any = None, **kwargs):
        super().__init__(model)
        self.config = config

    def is_data_free(self) -> bool:
        return False
