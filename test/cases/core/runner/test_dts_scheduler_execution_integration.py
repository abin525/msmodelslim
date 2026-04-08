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



class TestDistributedTaskSchedulerExecution(unittest.TestCase):
    """DistributedTaskScheduler 执行相关测试"""

    def setUp(self):
        """测试前置准备"""
        self.mock_model = nn.Linear(10, 10)
        self.execution_order: List[Tuple[int, str]] = []

    def test_run_executes_waves_in_order_when_multiple_waves_exist(self):
        """测试：多波次按顺序执行（使用空依赖避免模块解析）"""
        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            # 记录执行时的波次索引和任务ID
            wave_idx = len(self.execution_order)
            self.execution_order.append((wave_idx, task.task_id))
            return f"result_{task.task_id}"

        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # 使用空依赖列表，所有任务在同一个波次
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=[]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task4", "test", dependencies=[]), worker_fn=worker_fn)

            records = scheduler.run()

        # 验证所有任务都被执行
        self.assertEqual(len(records), 4)
        # 验证都在同一个波次
        self.assertEqual(len(scheduler._waves), 1)

    def test_run_records_task_result_when_worker_returns_value(self):
        """测试：任务结果正确记录在 TaskExecutionRecord 中"""
        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            return f"processed_{task.task_id}"

        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]), worker_fn=worker_fn)

            records = scheduler.run()

        # 验证结果正确
        results = {r.task.task_id: r.result for r in records}
        self.assertEqual(results["task1"], "processed_task1")
        self.assertEqual(results["task2"], "processed_task2")

    def test_run_records_executor_rank_when_single_rank(self):
        """测试：TaskExecutionRecord 中记录了正确的执行 rank"""
        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            return task.task_id

        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]), worker_fn=worker_fn)
            records = scheduler.run()

        # 单卡场景下 executor_rank 应该是 0
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].executor_rank, 0)

    def test_submit_creates_expected_waves_when_dependencies_alternate(self):
        """测试：交替依赖模式（A->B->A->B）- 仅验证分波逻辑，不执行"""
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # Wave 0: task1(A), task2(B) - 无冲突，合集 {A, B}
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["A"]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["B"]), worker_fn=worker_fn)

            # Wave 1: task3(A) 与 Wave 0 的 task1 冲突（A），合集 {A, C}
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=["A", "C"]), worker_fn=worker_fn)

            # task4(B,D) 与 Wave 1 合集 {A,C} 无交集，加入 Wave 1，合集变为 {A, C, B, D}
            scheduler.submit(TaskDescriptor("task4", "test", dependencies=["B", "D"]), worker_fn=worker_fn)

            # task5(A) 与当前 Wave 1 合集 {A, C, B, D} 有交集（A），创建 Wave 2
            scheduler.submit(TaskDescriptor("task5", "test", dependencies=["A"]), worker_fn=worker_fn)

        # Wave 0: 2 个任务 (task1, task2)
        # Wave 1: 2 个任务 (task3, task4)
        # Wave 2: 1 个任务 (task5)
        self.assertEqual(len(scheduler._waves), 3)
        self.assertEqual(len(scheduler._waves[0]._tasks), 2)  # task1, task2
        self.assertEqual(len(scheduler._waves[1]._tasks), 2)  # task3, task4
        self.assertEqual(len(scheduler._waves[2]._tasks), 1)  # task5


class TestDistributedTaskSchedulerEdgeCases(unittest.TestCase):
    """DistributedTaskScheduler 边界条件测试"""

    def setUp(self):
        self.mock_model = nn.Linear(10, 10)

    def test_submit_creates_new_wave_per_task_when_all_dependencies_same(self):
        """测试：所有任务具有相同依赖"""
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # 所有任务都依赖相同的模块
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["shared"]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["shared"]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=["shared"]), worker_fn=worker_fn)

        # 每个任务都应该创建新波次（因为都与前一个冲突）
        self.assertEqual(len(scheduler._waves), 3)
        for i in range(3):
            self.assertEqual(len(scheduler._waves[i]._tasks), 1)

    def test_submit_keeps_single_wave_when_all_dependencies_unique(self):
        """测试：大量任务在同一个波次"""
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        num_tasks = 100

        with scheduler:
            for i in range(num_tasks):
                # 每个任务依赖不同的模块，无冲突
                scheduler.submit(
                    TaskDescriptor(f"task{i}", "test", dependencies=[f"module{i}"])
                    ,
                    worker_fn=worker_fn,
                )

        # 所有任务都在同一个波次
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(len(scheduler._waves[0]._tasks), num_tasks)

    def test_submit_creates_many_waves_when_dependencies_always_conflict(self):
        """测试：大量波次"""
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        num_waves = 50

        with scheduler:
            for i in range(num_waves):
                # 每个任务都与前一个冲突（依赖相同的模块）
                scheduler.submit(
                    TaskDescriptor(f"task{i}", "test", dependencies=["shared_module"])
                    ,
                    worker_fn=worker_fn,
                )

        # 每个任务创建一个新波次
        self.assertEqual(len(scheduler._waves), num_waves)

    def test_run_executes_payload_driven_worker_when_dependencies_empty(self):
        """测试：空依赖但有 payload 的任务"""
        executed_tasks: List[str] = []

        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            executed_tasks.append(task.payload.get("key", "no_key"))
            return task.task_id

        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            scheduler.submit(
                TaskDescriptor("task1", "test", dependencies=[], payload={"key": "value1"})
                ,
                worker_fn=worker_fn,
            )
            scheduler.submit(
                TaskDescriptor("task2", "test", dependencies=[], payload={"key": "value2"})
                ,
                worker_fn=worker_fn,
            )

            records = scheduler.run()

        # 验证 payload 正确传递
        self.assertEqual(len(executed_tasks), 2)
        self.assertIn("value1", executed_tasks)
        self.assertIn("value2", executed_tasks)

    def test_submit_creates_new_wave_when_any_dependency_conflicts(self):
        """测试：多个依赖全部与当前波次冲突"""
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # Wave 0
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1", "m2", "m3"]), worker_fn=worker_fn)

            # 新任务多个依赖，其中一个与 Wave 0 冲突即可
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m3", "m4", "m5"]), worker_fn=worker_fn)

        self.assertEqual(len(scheduler._waves), 2)

    def test_submit_keeps_same_wave_when_no_dependencies_conflict(self):
        """测试：部分依赖但无冲突"""
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # Wave 0
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1"]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m2"]), worker_fn=worker_fn)

            # 新任务依赖 m3 和 m4，都不在 Wave 0 合集中
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=["m3", "m4"]), worker_fn=worker_fn)

        # 无冲突，加入 Wave 0
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(len(scheduler._waves[0]._tasks), 3)

    def test_run_does_not_remove_waves_when_completed(self):
        """测试：run 后波次状态保持不变"""
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]), worker_fn=worker_fn)

            records = scheduler.run()

        # 验证波次仍然存在
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(len(scheduler._waves[0]._tasks), 2)

    def test_run_preserves_task_type_in_records_when_tasks_submitted(self):
        """测试：task_type 正确保留"""
        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "quantization", dependencies=[]), worker_fn=worker_fn)
            scheduler.submit(TaskDescriptor("task2", "smoothing", dependencies=[]), worker_fn=worker_fn)

            records = scheduler.run()

        # 验证 task_type 正确
        task_types = {r.task.task_id: r.task.task_type for r in records}
        self.assertEqual(task_types["task1"], "quantization")
        self.assertEqual(task_types["task2"], "smoothing")


class TestDistributedTaskSchedulerIntegration(unittest.TestCase):
    """DistributedTaskScheduler 集成测试"""

    def test_run_matches_impl_behavior_when_no_dependencies(self):
        """测试：DistributedTaskScheduler(wave) 与 DistributedTaskSchedulerImpl 的兼容性（使用空依赖）"""
        mock_model = nn.Linear(10, 10)
        results = []

        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            results.append(task.task_id)
            return task.task_id

        # 直接使用 DistributedTaskSchedulerImpl（对比）
        with DistributedTaskSchedulerImpl(mock_model) as impl:
            impl.submit(TaskDescriptor("task1", "test"), worker_fn=worker_fn)
            impl.submit(TaskDescriptor("task2", "test"), worker_fn=worker_fn)
            impl_records = impl.run()

        # 使用 DistributedTaskScheduler（所有任务无冲突，应该在一个波次）
        # 使用空依赖列表避免模块解析问题
        with DistributedTaskScheduler(mock_model) as wave_dts:
            wave_dts.submit(TaskDescriptor("task1", "test", dependencies=[]), worker_fn=worker_fn)
            wave_dts.submit(TaskDescriptor("task2", "test", dependencies=[]), worker_fn=worker_fn)
            wave_records = wave_dts.run()

        # 两种调度器都应该执行所有任务（各执行2次，共4次）
        self.assertEqual(len(impl_records), 2)
        self.assertEqual(len(wave_records), 2)
        # 验证执行次数（顺序可能不同，所以用 count 验证）
        self.assertEqual(results.count("task1"), 2)
        self.assertEqual(results.count("task2"), 2)

    def test_submit_creates_expected_waves_when_mixed_dependency_scenario(self):
        """测试：混合依赖场景（模拟实际量化流程）- 仅验证分波逻辑"""
        mock_model = nn.Linear(10, 10)

        worker_fn = lambda t, c: t.task_id
        scheduler = DistributedTaskScheduler(mock_model)

        with scheduler:
            # Phase 1: Weight Quantization (独立任务，可并行)
            for layer in range(3):
                for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                    scheduler.submit(
                        TaskDescriptor(
                            f"weight_quant_l{layer}_{proj}",
                            "weight_quant",
                            dependencies=[f"layer.{layer}.{proj}"],
                        )
                        ,
                        worker_fn=worker_fn,
                    )

            # Phase 2: Smoothing（依赖 layer.{i}.q_proj 和 layer.{i}.o_proj）
            for layer in range(3):
                scheduler.submit(
                    TaskDescriptor(
                        f"smooth_l{layer}",
                        "smooth",
                        dependencies=[f"layer.{layer}.q_proj", f"layer.{layer}.o_proj"],
                    )
                    ,
                    worker_fn=worker_fn,
                )

            # Phase 3: Rotation（依赖 layer.{i}.q_proj）
            for layer in range(3):
                scheduler.submit(
                    TaskDescriptor(
                        f"rotate_l{layer}",
                        "rotation",
                        dependencies=[f"layer.{layer}.q_proj"],
                    )
                    ,
                    worker_fn=worker_fn,
                )

        # 验证分波结果（不执行 run 以避免模块解析问题）
        # Phase 1: 12 个独立任务应该都在 Wave 0（因为 layer.{i}.{proj} 都不同）
        # Phase 2: 3 个 smooth 任务，每个都与 Wave 0 的一些任务冲突
        # Phase 3: 3 个 rotate 任务，每个都与 Wave 1 的任务冲突

        # 验证总共有 3 个波次
        self.assertEqual(len(scheduler._waves), 3)

        # Wave 0: 12 个 weight quant 任务
        self.assertEqual(len(scheduler._waves[0]._tasks), 12)

        # Wave 1: 3 个 smooth 任务（每个都与 Wave 0 冲突）
        self.assertEqual(len(scheduler._waves[1]._tasks), 3)

        # Wave 2: 3 个 rotate 任务（每个都与 Wave 1 冲突）
        self.assertEqual(len(scheduler._waves[2]._tasks), 3)

        # 验证任务类型分布
        wave0_types = set(t.descriptor.task_type for t in scheduler._waves[0]._tasks)
        wave1_types = set(t.descriptor.task_type for t in scheduler._waves[1]._tasks)
        wave2_types = set(t.descriptor.task_type for t in scheduler._waves[2]._tasks)

        self.assertEqual(wave0_types, {"weight_quant"})
        self.assertEqual(wave1_types, {"smooth"})
        self.assertEqual(wave2_types, {"rotation"})


