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

from test.cases.core.runner.test_dts_scheduler_test_workers import _run_disable_parallel_worker


def _find_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestDistributedTaskSchedulerQueue(unittest.TestCase):
    """分布式任务队列操作单元测试

    测试范围：
        - 队列设置与获取
        - 队列清理
        - 初始状态
    """

    def setUp(self):
        """测试前置准备：确保队列初始为 None"""
        from msmodelslim.core.runner.distributed_task_scheduler import (
            clear_distributed_task_work_queue,
        )
        clear_distributed_task_work_queue()

    def tearDown(self):
        """测试后置清理"""
        from msmodelslim.core.runner.distributed_task_scheduler import (
            clear_distributed_task_work_queue,
        )
        clear_distributed_task_work_queue()

    def test_get_distributed_task_work_queue_returns_set_queue_when_set(self):
        """测试：设置和获取分布式任务工作队列"""
        from msmodelslim.core.runner.distributed_task_scheduler import (
            set_distributed_task_work_queue,
            get_distributed_task_work_queue,
        )
        mock_queue = MagicMock()

        set_distributed_task_work_queue(mock_queue)
        result = get_distributed_task_work_queue()

        self.assertEqual(result, mock_queue)

    def test_clear_distributed_task_work_queue_returns_none_when_cleared(self):
        """测试：清理队列重置全局变量"""
        from msmodelslim.core.runner.distributed_task_scheduler import (
            set_distributed_task_work_queue,
            get_distributed_task_work_queue,
            clear_distributed_task_work_queue,
        )
        mock_queue = MagicMock()
        set_distributed_task_work_queue(mock_queue)

        clear_distributed_task_work_queue()
        result = get_distributed_task_work_queue()

        self.assertIsNone(result)

    def test_get_distributed_task_work_queue_returns_none_when_never_set(self):
        """测试：初始状态队列为 None"""
        from msmodelslim.core.runner.distributed_task_scheduler import (
            get_distributed_task_work_queue,
        )

        result = get_distributed_task_work_queue()

        self.assertIsNone(result)


class TestSharedTaskParallelControl(unittest.TestCase):
    """DistributedTaskSchedulerImpl/DistributedTaskScheduler disable_parallel 行为验证。"""

    def test_disable_parallel_skips_sync_when_disable_parallel_true(self):
        import torch.multiprocessing as mp

        mp.set_start_method("spawn", force=True)
        world_size = 2
        results_queue = mp.Queue()
        master_port = _find_free_port()
        processes = []

        for rank in range(world_size):
            p = mp.Process(
                target=_run_disable_parallel_worker,
                args=(rank, world_size, results_queue, master_port),
            )
            p.start()
            processes.append(p)

        results = []
        for _ in range(world_size):
            results.append(results_queue.get())

        for p in processes:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
                p.join()

        results_by_rank = {r["rank"]: r for r in results}

        # default：owner-only 执行 + 同步到 all ranks
        self.assertEqual(results_by_rank[0]["impl_default"]["shared1"], 100.0)
        self.assertEqual(results_by_rank[1]["impl_default"]["shared1"], 100.0)
        self.assertEqual(results_by_rank[0]["impl_default"]["shared2"], 201.0)
        self.assertEqual(results_by_rank[1]["impl_default"]["shared2"], 201.0)

        # disable：所有 rank 都执行，且跳过同步 => shared 保持各自不同
        self.assertEqual(results_by_rank[0]["impl_disable"]["shared1"], 100.0)
        self.assertEqual(results_by_rank[1]["impl_disable"]["shared1"], 101.0)
        self.assertEqual(results_by_rank[0]["impl_disable"]["shared2"], 200.0)
        self.assertEqual(results_by_rank[1]["impl_disable"]["shared2"], 201.0)

        # Wave 包装一致性（该用例无 deps 冲突，等价于单波次）
        self.assertEqual(results_by_rank[0]["wave_default"]["shared1"], 100.0)
        self.assertEqual(results_by_rank[1]["wave_default"]["shared1"], 100.0)
        self.assertEqual(results_by_rank[0]["wave_default"]["shared2"], 201.0)
        self.assertEqual(results_by_rank[1]["wave_default"]["shared2"], 201.0)
        self.assertEqual(results_by_rank[0]["wave_disable"]["shared1"], 100.0)
        self.assertEqual(results_by_rank[1]["wave_disable"]["shared1"], 101.0)
        self.assertEqual(results_by_rank[0]["wave_disable"]["shared2"], 200.0)
        self.assertEqual(results_by_rank[1]["wave_disable"]["shared2"], 201.0)


if __name__ == "__main__":
    unittest.main()

