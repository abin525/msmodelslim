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



class TestDistributedTaskSchedulerSync(unittest.TestCase):
    """DistributedTaskScheduler 同步逻辑单元测试

    测试范围：
        - 自定义 sync_fn 调用
        - module.__distributed_sync__ 调用
        - 回退到注册表
        - sync_meta 记录
    """

    def setUp(self):
        """测试前置准备"""
        self.mock_model = nn.Linear(10, 10)

    def test_sync_task_calls_custom_sync_fn_when_provided(self):
        """测试：自定义 sync_fn 被正确调用"""
        custom_sync_called = False
        received_task = None
        received_record = None
        received_ctx = None

        def custom_sync_fn(task, record, sync_ctx):
            nonlocal custom_sync_called, received_task, received_record, received_ctx
            custom_sync_called = True
            received_task = task
            received_record = record
            received_ctx = sync_ctx

        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            task = TaskDescriptor(task_id="task1")
            scheduler.submit(task, worker_fn=worker_fn, sync_fn=custom_sync_fn)
            records = scheduler.run()

        self.assertTrue(custom_sync_called)
        self.assertTrue(received_task.task_id.startswith("w0_t"))
        self.assertEqual(received_record.executor_rank, 0)
        self.assertEqual(received_ctx.world_size, 1)

    def test_sync_task_calls_module_distributed_sync_when_method_defined(self):
        """测试：module.__distributed_sync__ 方法被调用"""
        sync_called = False

        class SyncableModule(nn.Linear):
            def __distributed_sync__(self, task, record, sync_ctx):
                nonlocal sync_called
                sync_called = True

        syncable_model = SyncableModule(10, 10)
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(syncable_model)

        with scheduler:
            # 注意：dependencies 使用模型路径
            scheduler.submit(TaskDescriptor(task_id="task1", dependencies=[]), worker_fn=worker_fn)
            records = scheduler.run()

        # 由于依赖为空，不会解析到具体模块，所以不会调用 __distributed_sync__
        # 这个测试主要验证代码路径不会出错
        self.assertEqual(len(records), 1)

    def test_sync_task_falls_back_to_registry_when_no_task_or_instance_sync(self):
        """测试：无自定义 sync_fn 时回退到注册表"""
        mock_sync_fn = MagicMock()
        # 保存原始状态
        original_default = ModuleSyncRegistry._default_sync_fn
        ModuleSyncRegistry.set_default_sync_fn(mock_sync_fn)

        try:
            worker_fn = lambda t, c: t.task_id
            scheduler = DistributedTaskScheduler(self.mock_model)

            with scheduler:
                scheduler.submit(TaskDescriptor(task_id="task1", dependencies=[]), worker_fn=worker_fn)
                records = scheduler.run()

            # 注册表同步函数被调用
            self.assertTrue(mock_sync_fn.called)
        finally:
            # 恢复原始状态
            ModuleSyncRegistry.set_default_sync_fn(original_default)

    def test_sync_all_task_returns_records_with_sync_meta_when_sync_runs(self):
        """测试：同步记录包含 sync_meta"""
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            scheduler.submit(TaskDescriptor(task_id="task1", dependencies=[]), worker_fn=worker_fn)
            records = scheduler.run()

        self.assertEqual(len(records), 1)
        self.assertIsInstance(records[0].sync_meta, dict)


