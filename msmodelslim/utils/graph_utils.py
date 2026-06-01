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

from torch import nn

from .dag_utils.torch_dag_adapter import TorchDAGAdapter


def get_module_by_name(model: nn.Module, submodule_key: str, prefix: str = None) -> nn.Module:
    """根据名称路径获取模型中的子模块。"""
    if prefix is not None:
        submodule_key = submodule_key[len(prefix) + 1 :]
    cur_mod = model
    for token in submodule_key.split('.'):
        cur_mod = getattr(cur_mod, token)
    return cur_mod


def extract_dag(model: nn.Module, dummy_input=None, hook_nodes=None, anti_method=None):
    return TorchDAGAdapter(model, dummy_input, hook_nodes=hook_nodes, anti_method=anti_method)
