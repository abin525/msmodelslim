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

# 符号由 __getattr__ 惰性加载；此处仅声明公开 API。
# pylint: disable=undefined-all-variable
__all__ = [
    'AntiOutlierAdapter',
    'ModelAdapter',
    'CalibratorAdapter',
    'MegatronLinearAdapter',
    'Linear',
    'register_paretoq_patches',
]


def __getattr__(name):
    if name == 'AntiOutlierAdapter':
        from .anti_outlier_adapter import AntiOutlierAdapter

        return AntiOutlierAdapter
    if name in ('ModelAdapter', 'CalibratorAdapter', 'Linear', 'MegatronLinearAdapter'):
        from . import modelslim_adapter

        return getattr(modelslim_adapter, name)
    if name == 'register_paretoq_patches':
        from .paretoq_feature import register_paretoq_patches

        return register_paretoq_patches
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
