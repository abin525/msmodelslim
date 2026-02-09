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
__all__ = [
    'Context',
    'SharedContext',
    'LocalContextFactory',
    'SharedContextFactory',
    'Namespace',
    'SharedNamespace',
    'IContextFactory',
    'IContext',
    'INamespace',
    'ContextManager',
    'get_current_context',
]

from .local_dict_context.context import LocalDictContext, LocalContextFactory, Namespace
from .shared_dict_context.context import SharedDictContext, SharedContextFactory, SharedNamespace
from .interface import IContextFactory, IContext, INamespace
from .base import ContextManager, get_current_context