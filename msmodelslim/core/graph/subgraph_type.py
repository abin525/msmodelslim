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
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from torch import nn as nn

if TYPE_CHECKING:
    from msmodelslim.ir import RMSNormBias


class Subgraph:
    pass


@dataclass
class LinearSubgraph(Subgraph):
    """单个 Linear 子图"""

    linear: nn.Linear
    linear_name: Optional[str] = None


@dataclass
class NonFusionSubgraph(Subgraph):
    """非融合操作符子图。"""

    linears: List[nn.Linear]
    linear_names: Optional[List[str]] = None


@dataclass
class NormLinearSubgraph(Subgraph):
    """norm(x) 后接多个 linear 的子图。"""

    norm: Union["RMSNormBias"]
    linears: List[nn.Linear]
    linear_names: Optional[List[str]] = None


@dataclass
class LinearLinearSubgraph(Subgraph):
    """linear2(linear1(x)) 子图。"""

    linear1: nn.Linear
    linear2: nn.Linear
    linear1_name: Optional[str] = None
    linear2_name: Optional[str] = None


@dataclass
class OVSubgraph(Subgraph):
    """Attention O/V 子图。"""

    o_proj: nn.Linear
    v_proj: nn.Linear
    num_attention_heads: int
    key_value_heads: int
    extra_config: Optional[Dict[str, Any]] = None
    o_proj_name: Optional[str] = None
    v_proj_name: Optional[str] = None


@dataclass
class UpDownSubgraph(Subgraph):
    """MLP up-down 子图。"""

    up_proj: nn.Linear
    down_proj: nn.Linear
    gate_proj: Optional[nn.Linear]
    up_proj_name: Optional[str] = None
    down_proj_name: Optional[str] = None
    gate_proj_name: Optional[str] = None
