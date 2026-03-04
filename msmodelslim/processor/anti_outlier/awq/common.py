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

from dataclasses import dataclass

import torch
import torch.nn as nn

from msmodelslim.processor.anti_outlier.awq.best_scales_search import AWQSearcher
from msmodelslim.processor.anti_outlier.awq.intermediate_cache import IntermediateCache

@dataclass
class AWQConfig:
    """AWQ algorithm configuration.

    Attributes:
        version: Config version for dispatch.
        awq_searcher: The AWQSearcher instance to use for scale searching.
    """
    version: int
    awq_searcher: AWQSearcher


@dataclass
class AWQContext:
    """Runtime context carrying pre-collected statistics for AWQ.

    Attributes:
        act_mean: Per-channel activation mean tensor (absolute values).
        inspect_module: The module being used for loss computation.
        inspect_module_args: Cached intermediate arguments for the inspect module.
    """
    act_mean: torch.Tensor
    inspect_module: nn.Module
    inspect_module_args: IntermediateCache