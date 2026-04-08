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



class TestDistributedTaskScheduler(unittest.TestCase):
    """DistributedTaskScheduler 单元测试"""

    def setUp(self):
        """测试前置准备"""
        self.mock_model = nn.Linear(10, 10)
        self.executed_tasks: List[str] = []

        def mock_worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            """模拟任务执行，记录执行的任务ID"""
            self.executed_tasks.append(task.task_id)
            return f"result_{task.task_id}"

        self.mock_worker_fn = mock_worker_fn

    def test_has_conflict_returns_true_when_first_task(self):
        """测试：第一个任务应该触发冲突（创建第一个波次）"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        task = TaskDescriptor(
            task_id="task1",
            task_type="test",
            dependencies=["module1"],
        )

        # 第一个任务应该返回 True（冲突，需要创建波次）
        self.assertTrue(scheduler._has_conflict(task))

    def test_has_conflict_returns_false_when_no_dependency_overlap(self):
        """测试：无冲突场景 - 新任务与当前波次无交集"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        # 先提交第一个任务创建波次
        task1 = TaskDescriptor(
            task_id="task1",
            task_type="test",
            dependencies=["module1", "module2"],
        )
        scheduler.submit(task1, worker_fn=self.mock_worker_fn)

        # 新任务与当前波次无交集
        task2 = TaskDescriptor(
            task_id="task2",
            task_type="test",
            dependencies=["module3"],
        )
        self.assertFalse(scheduler._has_conflict(task2))

    def test_has_conflict_returns_true_when_dependency_overlap_exists(self):
        """测试：有冲突场景 - 新任务与当前波次有交集"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        # 先提交任务创建波次
        task1 = TaskDescriptor(
            task_id="task1",
            task_type="test",
            dependencies=["module1", "module2"],
        )
        scheduler.submit(task1, worker_fn=self.mock_worker_fn)

        # 新任务与当前波次有交集（module1）
        task2 = TaskDescriptor(
            task_id="task2",
            task_type="test",
            dependencies=["module1", "module3"],
        )
        self.assertTrue(scheduler._has_conflict(task2))

    def test_has_conflict_returns_true_when_dependency_has_prefix_conflict(self):
        """测试：前缀依赖也视为冲突（浅层路径完全匹配）"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        # Wave 0: 先提交浅层依赖
        task1 = TaskDescriptor(
            task_id="task1",
            task_type="test",
            dependencies=["model.layers.0.self_attn"],
        )
        scheduler.submit(task1, worker_fn=self.mock_worker_fn)

        # 新任务依赖更深的子路径，应判定冲突
        task2 = TaskDescriptor(
            task_id="task2",
            task_type="test",
            dependencies=["model.layers.0.self_attn.q_proj"],
        )
        self.assertTrue(scheduler._has_conflict(task2))

        # 反向：当前波次更深，新任务更浅，也应冲突
        scheduler2 = DistributedTaskScheduler(self.mock_model)
        scheduler2.submit(
            TaskDescriptor(
                task_id="task_deep",
                task_type="test",
                dependencies=["model.layers.0.self_attn.q_proj"],
            )
            ,
            worker_fn=self.mock_worker_fn,
        )
        self.assertTrue(
            scheduler2._has_conflict(
                TaskDescriptor(
                    task_id="task_shallow",
                    task_type="test",
                    dependencies=["model.layers.0.self_attn"],
                )
            )
        )

    def test_submit_creates_expected_waves_when_dependencies_conflict_across_tasks(self):
        """测试：submit 方法正确创建波次"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # Wave 0: task1 和 task2 无冲突
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1"]), worker_fn=self.mock_worker_fn)
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m2"]), worker_fn=self.mock_worker_fn)

            # task3 与 Wave 0 冲突（m1），创建 Wave 1
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=["m1", "m3"]), worker_fn=self.mock_worker_fn)

            # task4 与 Wave 1 无冲突（m2 不在 Wave 1 合集中），加入 Wave 1
            scheduler.submit(TaskDescriptor("task4", "test", dependencies=["m2", "m4"]), worker_fn=self.mock_worker_fn)

            # task5 与 Wave 1 冲突（m3），创建 Wave 2
            scheduler.submit(TaskDescriptor("task5", "test", dependencies=["m3", "m5"]), worker_fn=self.mock_worker_fn)

        # 验证波次数量
        self.assertEqual(len(scheduler._waves), 3)

        # 验证每个波次的任务数量
        self.assertEqual(len(scheduler._waves[0]._tasks), 2)  # Wave 0: task1, task2
        self.assertEqual(len(scheduler._waves[1]._tasks), 2)  # Wave 1: task3, task4
        self.assertEqual(len(scheduler._waves[2]._tasks), 1)  # Wave 2: task5

        # 验证每个波次的 deps 合集
        self.assertEqual(scheduler._waves[0]._tasks[0].descriptor.dependencies, ["m1"])
        self.assertEqual(scheduler._waves[0]._tasks[1].descriptor.dependencies, ["m2"])
        self.assertEqual(scheduler._waves[1]._tasks[0].descriptor.dependencies, ["m1", "m3"])
        self.assertEqual(scheduler._waves[1]._tasks[1].descriptor.dependencies, ["m2", "m4"])

    def test_submit_raises_when_scheduler_closed(self):
        """测试：向已关闭的 scheduler 提交任务应报错"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1"]), worker_fn=self.mock_worker_fn)

        # 退出 with 块后 scheduler 已关闭
        with self.assertRaises(RuntimeError) as context:
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m2"]), worker_fn=self.mock_worker_fn)

        self.assertIn("closed", str(context.exception).lower())

    def test_run_executes_all_tasks_when_single_rank(self):
        """测试：单卡场景下的基本执行流程（使用空依赖避免模块解析）"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # 使用空依赖列表，分波逻辑仍能工作（空集与空集无交集）
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]), worker_fn=self.mock_worker_fn)
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]), worker_fn=self.mock_worker_fn)
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=[]), worker_fn=self.mock_worker_fn)

            records = scheduler.run()

        # 验证执行记录
        self.assertEqual(len(records), 3)
        self.assertEqual([r.task.task_id for r in records], ["task1", "task2", "task3"])

        # 验证所有任务都被执行
        self.assertEqual(sorted(self.executed_tasks), ["task1", "task2", "task3"])

    def test_run_returns_empty_records_when_no_tasks_submitted(self):
        """测试：空任务列表的执行"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            records = scheduler.run()

        self.assertEqual(len(records), 0)
        self.assertEqual(len(scheduler._waves), 0)

    def test_current_wave_deps_accumulates_when_tasks_submitted_to_same_wave(self):
        """测试：当前波次 deps 合集正确累积"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        # 初始状态
        self.assertEqual(len(scheduler._waves), 0)
        self.assertEqual(scheduler._current_wave_deps, set())

        # 提交第一个任务
        scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1", "m2"]), worker_fn=self.mock_worker_fn)
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(scheduler._current_wave_deps, {"m1", "m2"})

        # 提交无冲突任务，加入同一波次
        scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m3"]), worker_fn=self.mock_worker_fn)
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(scheduler._current_wave_deps, {"m1", "m2", "m3"})

        # 提交有冲突任务，创建新波次
        scheduler.submit(TaskDescriptor("task3", "test", dependencies=["m1"]), worker_fn=self.mock_worker_fn)
        self.assertEqual(len(scheduler._waves), 2)
        self.assertEqual(scheduler._current_wave_deps, {"m1"})  # 重置为新波次的 deps

    def test_submit_puts_tasks_in_same_wave_when_dependencies_empty(self):
        """测试：空依赖列表的任务处理"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # 第一个任务空依赖
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]), worker_fn=self.mock_worker_fn)
            # 第二个任务也是空依赖，与第一个无交集（都是空集）
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]), worker_fn=self.mock_worker_fn)

        # 两个空依赖任务应该在一个波次
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(len(scheduler._waves[0]._tasks), 2)

    def test_submit_distributes_tasks_into_waves_when_complex_dependency_pattern(self):
        """测试：复杂的分波场景验证"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        # 模拟实际量化场景：先量化所有层，再平滑部分层
        with scheduler:
            # Wave 0: 不同层的权重量化（无冲突）
            for i in range(4):
                scheduler.submit(
                    TaskDescriptor(
                        f"quantize_layer{i}_q",
                        "weight_quant",
                        dependencies=[f"layer.{i}.q_proj"],
                    )
                    ,
                    worker_fn=self.mock_worker_fn,
                )
                scheduler.submit(
                    TaskDescriptor(
                        f"quantize_layer{i}_k",
                        "weight_quant",
                        dependencies=[f"layer.{i}.k_proj"],
                    )
                    ,
                    worker_fn=self.mock_worker_fn,
                )

            # layer0.q_proj 已在 Wave 0，冲突，创建 Wave 1
            scheduler.submit(
                TaskDescriptor(
                    "smooth_layer0_q",
                    "smooth",
                    dependencies=["layer.0.q_proj", "layer.0.o_proj"],
                )
                ,
                worker_fn=self.mock_worker_fn,
            )

            # layer0.k_proj 在 Wave 0 但不在 Wave 1，加入 Wave 1
            scheduler.submit(
                TaskDescriptor(
                    "smooth_layer0_k",
                    "smooth",
                    dependencies=["layer.0.k_proj", "layer.0.v_proj"],
                )
                ,
                worker_fn=self.mock_worker_fn,
            )

            # layer0.o_proj 已在 Wave 1，冲突，创建 Wave 2
            scheduler.submit(
                TaskDescriptor(
                    "rotate_layer0_o",
                    "rotation",
                    dependencies=["layer.0.o_proj"],
                )
                ,
                worker_fn=self.mock_worker_fn,
            )

        # 验证波次分布
        self.assertEqual(len(scheduler._waves), 3)
        self.assertEqual(len(scheduler._waves[0]._tasks), 8)  # 8 个量化任务
        self.assertEqual(len(scheduler._waves[1]._tasks), 2)  # 2 个平滑任务
        self.assertEqual(len(scheduler._waves[2]._tasks), 1)  # 1 个旋转任务


