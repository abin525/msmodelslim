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

"""
DistributedTaskScheduler（分波调度器）的单元测试

测试范围：
    - _has_conflict 冲突检测逻辑
    - submit 分波逻辑
    - 单卡场景下的基本执行流程
"""

import unittest
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import torch
import torch.nn as nn

from msmodelslim.core.runner.distributed_task_scheduler import (
    DistributedTaskScheduler,
    DistributedTaskSchedulerImpl,
    ModuleSyncRegistry,
    TaskDescriptor,
    TaskExecutionRecord,
    TaskSyncContext,
)


def _reregister_linear_autoweight_if_linear_loaded() -> None:
    import sys

    if "msmodelslim.processor.quant.linear" not in sys.modules:
        return
    try:
        from msmodelslim.core.quantizer.base import AutoWeightQuantizer
        from msmodelslim.processor.quant.linear import _sync_auto_weight_quantizer_data_free_shared
    except Exception:
        # 某些分支/版本不包含该同步函数；该 reregister 仅用于避免“污染”其它用例，缺失时跳过即可。
        return

    ModuleSyncRegistry.register_type(AutoWeightQuantizer, _sync_auto_weight_quantizer_data_free_shared)



class TestModuleSyncCommonModules(unittest.TestCase):
    """常见模块同步覆盖单元测试

    测试范围：
        - nn.Linear/nn.Embedding/nn.Sequential 等常见模块注册与解析
        - 多模块同时注册
        - 子类解析优先级
    """

    def setUp(self):
        """测试前置准备：保存并清理注册表"""
        self._original_type_sync_fns = ModuleSyncRegistry._type_sync_fns.copy()
        self._original_default_sync_fn = ModuleSyncRegistry._default_sync_fn
        ModuleSyncRegistry._type_sync_fns.clear()

    def tearDown(self):
        """测试后置清理（原地写回类型同步表，避免替换 dict 引用）。"""
        ModuleSyncRegistry._type_sync_fns.clear()
        ModuleSyncRegistry._type_sync_fns.update(self._original_type_sync_fns)
        ModuleSyncRegistry._default_sync_fn = self._original_default_sync_fn
        _reregister_linear_autoweight_if_linear_loaded()

    def test_resolve_returns_registered_fn_when_linear_registered(self):
        """测试：nn.Linear 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Linear, mock_sync_fn)
        linear_module = nn.Linear(10, 20)

        result = ModuleSyncRegistry.resolve(linear_module)

        self.assertEqual(result, mock_sync_fn)

    def test_resolve_returns_registered_fn_when_embedding_registered(self):
        """测试：nn.Embedding 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Embedding, mock_sync_fn)
        embedding_module = nn.Embedding(1000, 128)

        result = ModuleSyncRegistry.resolve(embedding_module)

        self.assertEqual(result, mock_sync_fn)

    def test_resolve_returns_registered_fn_when_sequential_registered(self):
        """测试：nn.Sequential 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Sequential, mock_sync_fn)
        sequential_module = nn.Sequential(nn.Linear(10, 10), nn.ReLU())

        result = ModuleSyncRegistry.resolve(sequential_module)

        self.assertEqual(result, mock_sync_fn)

    def test_resolve_returns_expected_fn_when_multiple_module_types_registered(self):
        """测试：多个常见模块同时注册且都能解析"""
        mock_linear_fn = MagicMock()
        mock_embedding_fn = MagicMock()
        mock_sequential_fn = MagicMock()

        ModuleSyncRegistry.register_type(nn.Linear, mock_linear_fn)
        ModuleSyncRegistry.register_type(nn.Embedding, mock_embedding_fn)
        ModuleSyncRegistry.register_type(nn.Sequential, mock_sequential_fn)

        linear = nn.Linear(10, 10)
        embedding = nn.Embedding(100, 64)
        sequential = nn.Sequential(nn.Linear(5, 5))

        self.assertEqual(ModuleSyncRegistry.resolve(linear), mock_linear_fn)
        self.assertEqual(ModuleSyncRegistry.resolve(embedding), mock_embedding_fn)
        self.assertEqual(ModuleSyncRegistry.resolve(sequential), mock_sequential_fn)

    def test_resolve_returns_linear_fn_when_linear_and_module_registered(self):
        """测试：解析使用第一个匹配的类型注册

        注意：当前实现按注册顺序遍历，先匹配的先返回。
        若要实现"最具体类型匹配"，需按 MRO 排序后遍历。
        """
        mock_linear_fn = MagicMock()
        mock_module_fn = MagicMock()

        # 按正确顺序注册：先子类，后基类
        # 这样遍历时会先匹配到 nn.Linear
        ModuleSyncRegistry.register_type(nn.Linear, mock_linear_fn)
        ModuleSyncRegistry.register_type(nn.Module, mock_module_fn)

        linear_module = nn.Linear(10, 10)
        result = ModuleSyncRegistry.resolve(linear_module)

        # 先注册的 nn.Linear 会先被匹配到
        self.assertEqual(result, mock_linear_fn)

    def test_resolve_returns_registered_fn_when_conv2d_registered(self):
        """测试：nn.Conv2d 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Conv2d, mock_sync_fn)
        conv_module = nn.Conv2d(3, 64, 3)

        result = ModuleSyncRegistry.resolve(conv_module)

        self.assertEqual(result, mock_sync_fn)

    def test_resolve_returns_registered_fn_when_layer_norm_registered(self):
        """测试：nn.LayerNorm 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.LayerNorm, mock_sync_fn)
        ln_module = nn.LayerNorm(128)

        result = ModuleSyncRegistry.resolve(ln_module)

        self.assertEqual(result, mock_sync_fn)


