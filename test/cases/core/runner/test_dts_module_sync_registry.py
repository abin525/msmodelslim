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
    """linear 模块若在别处已导入，会注册 AutoWeightQuantizer；本测试类会清空/恢复表，需在 tearDown 补回。"""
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



class TestModuleSyncRegistry(unittest.TestCase):
    """ModuleSyncRegistry 单元测试

    测试范围：
        - 模块类型注册与解析
        - 默认同步函数设置
        - 边界条件（None 模块、未注册类型）
    """

    def setUp(self):
        """测试前置准备：清理注册表状态"""
        # 保存原始状态
        self._original_type_sync_fns = ModuleSyncRegistry._type_sync_fns.copy()
        self._original_default_sync_fn = ModuleSyncRegistry._default_sync_fn
        # 清理注册表
        ModuleSyncRegistry._type_sync_fns.clear()

    def tearDown(self):
        """测试后置清理：恢复注册表状态（原地写回，避免替换 dict 引用导致后续用例读到陈旧表）。"""
        ModuleSyncRegistry._type_sync_fns.clear()
        ModuleSyncRegistry._type_sync_fns.update(self._original_type_sync_fns)
        ModuleSyncRegistry._default_sync_fn = self._original_default_sync_fn
        _reregister_linear_autoweight_if_linear_loaded()

    def test_register_type_adds_mapping_when_valid_module_type(self):
        """测试：注册有效模块类型成功"""
        mock_sync_fn = MagicMock()

        ModuleSyncRegistry.register_type(nn.Linear, mock_sync_fn)

        self.assertIn(nn.Linear, ModuleSyncRegistry._type_sync_fns)
        self.assertEqual(ModuleSyncRegistry._type_sync_fns[nn.Linear], mock_sync_fn)

    def test_set_default_sync_fn_sets_default_when_called(self):
        """测试：设置默认同步函数成功"""
        mock_default_fn = MagicMock()

        ModuleSyncRegistry.set_default_sync_fn(mock_default_fn)

        self.assertEqual(ModuleSyncRegistry._default_sync_fn, mock_default_fn)

    def test_resolve_returns_registered_fn_when_module_type_registered(self):
        """测试：解析已注册类型返回注册的函数"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Linear, mock_sync_fn)
        module = nn.Linear(10, 10)

        result = ModuleSyncRegistry.resolve(module)

        self.assertEqual(result, mock_sync_fn)

    def test_resolve_returns_default_when_module_type_unregistered(self):
        """测试：未注册类型返回默认同步函数"""
        # 先设置一个默认函数
        mock_default_fn = MagicMock()
        ModuleSyncRegistry.set_default_sync_fn(mock_default_fn)
        # 使用未注册的模块类型
        module = nn.Conv2d(3, 16, 3)

        result = ModuleSyncRegistry.resolve(module)

        self.assertEqual(result, mock_default_fn)

    def test_resolve_returns_default_when_module_is_none(self):
        """测试：None 模块返回默认同步函数"""
        mock_default_fn = MagicMock()
        ModuleSyncRegistry.set_default_sync_fn(mock_default_fn)

        result = ModuleSyncRegistry.resolve(None)

        self.assertEqual(result, mock_default_fn)

    def test_register_type_overrides_existing_when_same_type_registered_twice(self):
        """测试：覆盖已有注册"""
        mock_fn1 = MagicMock()
        mock_fn2 = MagicMock()
        ModuleSyncRegistry.register_type(nn.Linear, mock_fn1)

        ModuleSyncRegistry.register_type(nn.Linear, mock_fn2)

        self.assertEqual(ModuleSyncRegistry._type_sync_fns[nn.Linear], mock_fn2)


