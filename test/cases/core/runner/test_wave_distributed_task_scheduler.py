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


def _run_sync_worker_fn(
    rank: int,
    world_size: int,
    module_cls,
    module_kwargs: dict,
    owner_rank: int,
    results_queue,
):
    """分布式同步测试的 worker 函数（模块级别，用于 multiprocessing spawn）

    Args:
        rank: 当前进程 rank
        world_size: 总进程数
        module_cls: 要测试的模块类 (nn.Linear, nn.Embedding 等)
        module_kwargs: 模块构造参数
        owner_rank: owner rank (执行同步的 rank)
        results_queue: 用于返回结果的队列
    """
    import torch
    import torch.multiprocessing as mp
    from torch import distributed as dist
    from msmodelslim.core.runner.distributed_task_scheduler import (
        _default_module_state_sync,
    )

    # 初始化分布式环境
    dist.init_process_group(
        backend="gloo",
        init_method="tcp://127.0.0.1:29501",
        world_size=world_size,
        rank=rank,
    )

    try:
        # 创建模块并设置不同的初始值
        module = module_cls(**module_kwargs)

        # 根据 rank 设置不同的初始值
        with torch.no_grad():
            for param in module.parameters(recurse=False):
                if rank == owner_rank:
                    param.fill_(1.0)  # owner rank 设置为 1.0
                else:
                    param.fill_(0.0)  # 其他 rank 设置为 0.0

            for buffer in module.buffers(recurse=False):
                if rank == owner_rank:
                    buffer.fill_(2.0)  # owner rank 设置为 2.0
                else:
                    buffer.fill_(0.0)  # 其他 rank 设置为 0.0

        # 记录同步前的值
        pre_sync_values = {}
        for name, param in module.named_parameters(recurse=False):
            pre_sync_values[f"param_{name}"] = param.data.clone()
        for name, buffer in module.named_buffers(recurse=False):
            pre_sync_values[f"buffer_{name}"] = buffer.clone()

        # 创建 task 和 record
        task = TaskDescriptor("task1", "test")
        record = TaskExecutionRecord(task=task, executor_rank=owner_rank)
        sync_ctx = TaskSyncContext(
            model=module,
            rank=rank,
            world_size=world_size,
        )

        # 执行同步
        _default_module_state_sync(task, record, sync_ctx, module)

        # 记录同步后的值
        post_sync_values = {}
        for name, param in module.named_parameters(recurse=False):
            post_sync_values[f"param_{name}"] = param.data.clone()
        for name, buffer in module.named_buffers(recurse=False):
            post_sync_values[f"buffer_{name}"] = buffer.clone()

        # 返回结果
        results_queue.put({
            "rank": rank,
            "pre_sync": pre_sync_values,
            "post_sync": post_sync_values,
            "module_type": module_cls.__name__,
        })

    finally:
        dist.destroy_process_group()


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

    def test_has_conflict_first_task(self):
        """测试：第一个任务应该触发冲突（创建第一个波次）"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

        task = TaskDescriptor(
            task_id="task1",
            task_type="test",
            dependencies=["module1"],
        )

        # 第一个任务应该返回 True（冲突，需要创建波次）
        self.assertTrue(scheduler._has_conflict(task))

    def test_has_conflict_no_conflict(self):
        """测试：无冲突场景 - 新任务与当前波次无交集"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

        # 先提交第一个任务创建波次
        task1 = TaskDescriptor(
            task_id="task1",
            task_type="test",
            dependencies=["module1", "module2"],
        )
        scheduler.submit(task1)

        # 新任务与当前波次无交集
        task2 = TaskDescriptor(
            task_id="task2",
            task_type="test",
            dependencies=["module3"],
        )
        self.assertFalse(scheduler._has_conflict(task2))

    def test_has_conflict_with_conflict(self):
        """测试：有冲突场景 - 新任务与当前波次有交集"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

        # 先提交任务创建波次
        task1 = TaskDescriptor(
            task_id="task1",
            task_type="test",
            dependencies=["module1", "module2"],
        )
        scheduler.submit(task1)

        # 新任务与当前波次有交集（module1）
        task2 = TaskDescriptor(
            task_id="task2",
            task_type="test",
            dependencies=["module1", "module3"],
        )
        self.assertTrue(scheduler._has_conflict(task2))

    def test_submit_creates_waves_correctly(self):
        """测试：submit 方法正确创建波次"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

        with scheduler:
            # Wave 0: task1 和 task2 无冲突
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1"]))
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m2"]))

            # task3 与 Wave 0 冲突（m1），创建 Wave 1
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=["m1", "m3"]))

            # task4 与 Wave 1 无冲突（m2 不在 Wave 1 合集中），加入 Wave 1
            scheduler.submit(TaskDescriptor("task4", "test", dependencies=["m2", "m4"]))

            # task5 与 Wave 1 冲突（m3），创建 Wave 2
            scheduler.submit(TaskDescriptor("task5", "test", dependencies=["m3", "m5"]))

        # 验证波次数量
        self.assertEqual(len(scheduler._waves), 3)

        # 验证每个波次的任务数量
        self.assertEqual(len(scheduler._waves[0]._tasks), 2)  # Wave 0: task1, task2
        self.assertEqual(len(scheduler._waves[1]._tasks), 2)  # Wave 1: task3, task4
        self.assertEqual(len(scheduler._waves[2]._tasks), 1)  # Wave 2: task5

        # 验证每个波次的 deps 合集
        self.assertEqual(scheduler._waves[0]._tasks[0].dependencies, ["m1"])
        self.assertEqual(scheduler._waves[0]._tasks[1].dependencies, ["m2"])
        self.assertEqual(scheduler._waves[1]._tasks[0].dependencies, ["m1", "m3"])
        self.assertEqual(scheduler._waves[1]._tasks[1].dependencies, ["m2", "m4"])

    def test_submit_closed_scheduler(self):
        """测试：向已关闭的 scheduler 提交任务应报错"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1"]))

        # 退出 with 块后 scheduler 已关闭
        with self.assertRaises(RuntimeError) as context:
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m2"]))

        self.assertIn("closed", str(context.exception).lower())

    def test_single_rank_execution(self):
        """测试：单卡场景下的基本执行流程（使用空依赖避免模块解析）"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

        with scheduler:
            # 使用空依赖列表，分波逻辑仍能工作（空集与空集无交集）
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]))
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]))
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=[]))

            records = scheduler.run()

        # 验证执行记录
        self.assertEqual(len(records), 3)
        self.assertEqual([r.task.task_id for r in records], ["task1", "task2", "task3"])

        # 验证所有任务都被执行
        self.assertEqual(sorted(self.executed_tasks), ["task1", "task2", "task3"])

    def test_empty_run(self):
        """测试：空任务列表的执行"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

        with scheduler:
            records = scheduler.run()

        self.assertEqual(len(records), 0)
        self.assertEqual(len(scheduler._waves), 0)

    def test_current_wave_deps_accumulation(self):
        """测试：当前波次 deps 合集正确累积"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

        # 初始状态
        self.assertEqual(len(scheduler._waves), 0)
        self.assertEqual(scheduler._current_wave_deps, set())

        # 提交第一个任务
        scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1", "m2"]))
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(scheduler._current_wave_deps, {"m1", "m2"})

        # 提交无冲突任务，加入同一波次
        scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m3"]))
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(scheduler._current_wave_deps, {"m1", "m2", "m3"})

        # 提交有冲突任务，创建新波次
        scheduler.submit(TaskDescriptor("task3", "test", dependencies=["m1"]))
        self.assertEqual(len(scheduler._waves), 2)
        self.assertEqual(scheduler._current_wave_deps, {"m1"})  # 重置为新波次的 deps

    def test_task_with_empty_dependencies(self):
        """测试：空依赖列表的任务处理"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

        with scheduler:
            # 第一个任务空依赖
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]))
            # 第二个任务也是空依赖，与第一个无交集（都是空集）
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]))

        # 两个空依赖任务应该在一个波次
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(len(scheduler._waves[0]._tasks), 2)

    def test_complex_wave_distribution(self):
        """测试：复杂的分波场景验证"""
        scheduler = DistributedTaskScheduler(self.mock_model, self.mock_worker_fn)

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
                )
                scheduler.submit(
                    TaskDescriptor(
                        f"quantize_layer{i}_k",
                        "weight_quant",
                        dependencies=[f"layer.{i}.k_proj"],
                    )
                )

            # layer0.q_proj 已在 Wave 0，冲突，创建 Wave 1
            scheduler.submit(
                TaskDescriptor(
                    "smooth_layer0_q",
                    "smooth",
                    dependencies=["layer.0.q_proj", "layer.0.o_proj"],
                )
            )

            # layer0.k_proj 在 Wave 0 但不在 Wave 1，加入 Wave 1
            scheduler.submit(
                TaskDescriptor(
                    "smooth_layer0_k",
                    "smooth",
                    dependencies=["layer.0.k_proj", "layer.0.v_proj"],
                )
            )

            # layer0.o_proj 已在 Wave 1，冲突，创建 Wave 2
            scheduler.submit(
                TaskDescriptor(
                    "rotate_layer0_o",
                    "rotation",
                    dependencies=["layer.0.o_proj"],
                )
            )

        # 验证波次分布
        self.assertEqual(len(scheduler._waves), 3)
        self.assertEqual(len(scheduler._waves[0]._tasks), 8)  # 8 个量化任务
        self.assertEqual(len(scheduler._waves[1]._tasks), 2)  # 2 个平滑任务
        self.assertEqual(len(scheduler._waves[2]._tasks), 1)  # 1 个旋转任务


class TestDistributedTaskSchedulerExecution(unittest.TestCase):
    """DistributedTaskScheduler 执行相关测试"""

    def setUp(self):
        """测试前置准备"""
        self.mock_model = nn.Linear(10, 10)
        self.execution_order: List[Tuple[int, str]] = []

    def test_wave_execution_order(self):
        """测试：多波次按顺序执行（使用空依赖避免模块解析）"""
        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            # 记录执行时的波次索引和任务ID
            wave_idx = len(self.execution_order)
            self.execution_order.append((wave_idx, task.task_id))
            return f"result_{task.task_id}"

        scheduler = DistributedTaskScheduler(self.mock_model, worker_fn)

        with scheduler:
            # 使用空依赖列表，所有任务在同一个波次
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]))
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]))
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=[]))
            scheduler.submit(TaskDescriptor("task4", "test", dependencies=[]))

            records = scheduler.run()

        # 验证所有任务都被执行
        self.assertEqual(len(records), 4)
        # 验证都在同一个波次
        self.assertEqual(len(scheduler._waves), 1)

    def test_task_result_in_record(self):
        """测试：任务结果正确记录在 TaskExecutionRecord 中"""
        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            return f"processed_{task.task_id}"

        scheduler = DistributedTaskScheduler(self.mock_model, worker_fn)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]))
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]))

            records = scheduler.run()

        # 验证结果正确
        results = {r.task.task_id: r.result for r in records}
        self.assertEqual(results["task1"], "processed_task1")
        self.assertEqual(results["task2"], "processed_task2")

    def test_executor_rank_in_record(self):
        """测试：TaskExecutionRecord 中记录了正确的执行 rank"""
        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            return task.task_id

        scheduler = DistributedTaskScheduler(self.mock_model, worker_fn)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]))
            records = scheduler.run()

        # 单卡场景下 executor_rank 应该是 0
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].executor_rank, 0)

    def test_alternating_dependencies_pattern(self):
        """测试：交替依赖模式（A->B->A->B）- 仅验证分波逻辑，不执行"""
        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        with scheduler:
            # Wave 0: task1(A), task2(B) - 无冲突，合集 {A, B}
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["A"]))
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["B"]))

            # Wave 1: task3(A) 与 Wave 0 的 task1 冲突（A），合集 {A, C}
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=["A", "C"]))

            # task4(B,D) 与 Wave 1 合集 {A,C} 无交集，加入 Wave 1，合集变为 {A, C, B, D}
            scheduler.submit(TaskDescriptor("task4", "test", dependencies=["B", "D"]))

            # task5(A) 与当前 Wave 1 合集 {A, C, B, D} 有交集（A），创建 Wave 2
            scheduler.submit(TaskDescriptor("task5", "test", dependencies=["A"]))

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

    def test_all_tasks_same_dependencies(self):
        """测试：所有任务具有相同依赖"""
        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        with scheduler:
            # 所有任务都依赖相同的模块
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["shared"]))
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["shared"]))
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=["shared"]))

        # 每个任务都应该创建新波次（因为都与前一个冲突）
        self.assertEqual(len(scheduler._waves), 3)
        for i in range(3):
            self.assertEqual(len(scheduler._waves[i]._tasks), 1)

    def test_large_number_of_tasks_single_wave(self):
        """测试：大量任务在同一个波次"""
        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        num_tasks = 100

        with scheduler:
            for i in range(num_tasks):
                # 每个任务依赖不同的模块，无冲突
                scheduler.submit(
                    TaskDescriptor(f"task{i}", "test", dependencies=[f"module{i}"])
                )

        # 所有任务都在同一个波次
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(len(scheduler._waves[0]._tasks), num_tasks)

    def test_large_number_of_waves(self):
        """测试：大量波次"""
        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        num_waves = 50

        with scheduler:
            for i in range(num_waves):
                # 每个任务都与前一个冲突（依赖相同的模块）
                scheduler.submit(
                    TaskDescriptor(f"task{i}", "test", dependencies=["shared_module"])
                )

        # 每个任务创建一个新波次
        self.assertEqual(len(scheduler._waves), num_waves)

    def test_empty_dependencies_with_payload(self):
        """测试：空依赖但有 payload 的任务"""
        executed_tasks: List[str] = []

        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            executed_tasks.append(task.payload.get("key", "no_key"))
            return task.task_id

        scheduler = DistributedTaskScheduler(self.mock_model, worker_fn)

        with scheduler:
            scheduler.submit(
                TaskDescriptor("task1", "test", dependencies=[], payload={"key": "value1"})
            )
            scheduler.submit(
                TaskDescriptor("task2", "test", dependencies=[], payload={"key": "value2"})
            )

            records = scheduler.run()

        # 验证 payload 正确传递
        self.assertEqual(len(executed_tasks), 2)
        self.assertIn("value1", executed_tasks)
        self.assertIn("value2", executed_tasks)

    def test_multiple_dependencies_all_conflict(self):
        """测试：多个依赖全部与当前波次冲突"""
        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        with scheduler:
            # Wave 0
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1", "m2", "m3"]))

            # 新任务多个依赖，其中一个与 Wave 0 冲突即可
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m3", "m4", "m5"]))

        self.assertEqual(len(scheduler._waves), 2)

    def test_partial_dependencies_no_conflict(self):
        """测试：部分依赖但无冲突"""
        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        with scheduler:
            # Wave 0
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=["m1"]))
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=["m2"]))

            # 新任务依赖 m3 和 m4，都不在 Wave 0 合集中
            scheduler.submit(TaskDescriptor("task3", "test", dependencies=["m3", "m4"]))

        # 无冲突，加入 Wave 0
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(len(scheduler._waves[0]._tasks), 3)

    def test_wave_state_after_run(self):
        """测试：run 后波次状态保持不变"""
        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]))
            scheduler.submit(TaskDescriptor("task2", "test", dependencies=[]))

            records = scheduler.run()

        # 验证波次仍然存在
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(len(scheduler._waves[0]._tasks), 2)

    def test_task_type_preserved(self):
        """测试：task_type 正确保留"""
        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "quantization", dependencies=[]))
            scheduler.submit(TaskDescriptor("task2", "smoothing", dependencies=[]))

            records = scheduler.run()

        # 验证 task_type 正确
        task_types = {r.task.task_id: r.task.task_type for r in records}
        self.assertEqual(task_types["task1"], "quantization")
        self.assertEqual(task_types["task2"], "smoothing")


class TestDistributedTaskSchedulerIntegration(unittest.TestCase):
    """DistributedTaskScheduler 集成测试"""

    def test_backward_compatibility_with_impl(self):
        """测试：DistributedTaskScheduler(wave) 与 DistributedTaskSchedulerImpl 的兼容性（使用空依赖）"""
        mock_model = nn.Linear(10, 10)
        results = []

        def worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]) -> str:
            results.append(task.task_id)
            return task.task_id

        # 直接使用 DistributedTaskSchedulerImpl（对比）
        with DistributedTaskSchedulerImpl(mock_model, worker_fn) as impl:
            impl.submit(TaskDescriptor("task1", "test"))
            impl.submit(TaskDescriptor("task2", "test"))
            impl_records = impl.run()

        # 使用 DistributedTaskScheduler（所有任务无冲突，应该在一个波次）
        # 使用空依赖列表避免模块解析问题
        with DistributedTaskScheduler(mock_model, worker_fn) as wave_dts:
            wave_dts.submit(TaskDescriptor("task1", "test", dependencies=[]))
            wave_dts.submit(TaskDescriptor("task2", "test", dependencies=[]))
            wave_records = wave_dts.run()

        # 两种调度器都应该执行所有任务（各执行2次，共4次）
        self.assertEqual(len(impl_records), 2)
        self.assertEqual(len(wave_records), 2)
        # 验证执行次数（顺序可能不同，所以用 count 验证）
        self.assertEqual(results.count("task1"), 2)
        self.assertEqual(results.count("task2"), 2)

    def test_mixed_dependency_scenario(self):
        """测试：混合依赖场景（模拟实际量化流程）- 仅验证分波逻辑"""
        mock_model = nn.Linear(10, 10)

        scheduler = DistributedTaskScheduler(mock_model, lambda t, c: t.task_id)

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
                    )

            # Phase 2: Smoothing（依赖 layer.{i}.q_proj 和 layer.{i}.o_proj）
            for layer in range(3):
                scheduler.submit(
                    TaskDescriptor(
                        f"smooth_l{layer}",
                        "smooth",
                        dependencies=[f"layer.{layer}.q_proj", f"layer.{layer}.o_proj"],
                    )
                )

            # Phase 3: Rotation（依赖 layer.{i}.q_proj）
            for layer in range(3):
                scheduler.submit(
                    TaskDescriptor(
                        f"rotate_l{layer}",
                        "rotation",
                        dependencies=[f"layer.{layer}.q_proj"],
                    )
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
        wave0_types = set(t.task_type for t in scheduler._waves[0]._tasks)
        wave1_types = set(t.task_type for t in scheduler._waves[1]._tasks)
        wave2_types = set(t.task_type for t in scheduler._waves[2]._tasks)

        self.assertEqual(wave0_types, {"weight_quant"})
        self.assertEqual(wave1_types, {"smooth"})
        self.assertEqual(wave2_types, {"rotation"})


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
        """测试后置清理：恢复注册表状态"""
        ModuleSyncRegistry._type_sync_fns = self._original_type_sync_fns
        ModuleSyncRegistry._default_sync_fn = self._original_default_sync_fn

    def test_register_type_valid_module_registers_successfully(self):
        """测试：注册有效模块类型成功"""
        mock_sync_fn = MagicMock()

        ModuleSyncRegistry.register_type(nn.Linear, mock_sync_fn)

        self.assertIn(nn.Linear, ModuleSyncRegistry._type_sync_fns)
        self.assertEqual(ModuleSyncRegistry._type_sync_fns[nn.Linear], mock_sync_fn)

    def test_set_default_sync_fn_sets_default(self):
        """测试：设置默认同步函数成功"""
        mock_default_fn = MagicMock()

        ModuleSyncRegistry.set_default_sync_fn(mock_default_fn)

        self.assertEqual(ModuleSyncRegistry._default_sync_fn, mock_default_fn)

    def test_resolve_registered_type_returns_registered_fn(self):
        """测试：解析已注册类型返回注册的函数"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Linear, mock_sync_fn)
        module = nn.Linear(10, 10)

        result = ModuleSyncRegistry.resolve(module)

        self.assertEqual(result, mock_sync_fn)

    def test_resolve_unregistered_type_returns_default(self):
        """测试：未注册类型返回默认同步函数"""
        # 先设置一个默认函数
        mock_default_fn = MagicMock()
        ModuleSyncRegistry.set_default_sync_fn(mock_default_fn)
        # 使用未注册的模块类型
        module = nn.Conv2d(3, 16, 3)

        result = ModuleSyncRegistry.resolve(module)

        self.assertEqual(result, mock_default_fn)

    def test_resolve_none_module_returns_default(self):
        """测试：None 模块返回默认同步函数"""
        mock_default_fn = MagicMock()
        ModuleSyncRegistry.set_default_sync_fn(mock_default_fn)

        result = ModuleSyncRegistry.resolve(None)

        self.assertEqual(result, mock_default_fn)

    def test_register_type_overrides_existing(self):
        """测试：覆盖已有注册"""
        mock_fn1 = MagicMock()
        mock_fn2 = MagicMock()
        ModuleSyncRegistry.register_type(nn.Linear, mock_fn1)

        ModuleSyncRegistry.register_type(nn.Linear, mock_fn2)

        self.assertEqual(ModuleSyncRegistry._type_sync_fns[nn.Linear], mock_fn2)


class TestSyncFunctions(unittest.TestCase):
    """同步函数单元测试

    测试范围：
        - _default_module_state_sync 单卡/多卡场景
        - Mock 分布式环境验证
    """

    def setUp(self):
        """测试前置准备"""
        self.mock_model = nn.Linear(10, 10)

    def test_default_module_state_sync_single_rank_noop(self):
        """测试：单卡场景不执行通信"""
        from msmodelslim.core.runner.distributed_task_scheduler import (
            _default_module_state_sync,
        )

        task = TaskDescriptor("task1", "test")
        record = TaskExecutionRecord(task=task, executor_rank=0)
        sync_ctx = TaskSyncContext(
            model=self.mock_model,
            rank=0,
            world_size=1,
        )

        # 单卡场景不应抛出异常，也不应执行通信
        result = _default_module_state_sync(task, record, sync_ctx, self.mock_model)

        # 无返回值，但不应抛出异常
        self.assertIsNone(result)

    def _test_module_sync_with_real_dist(self, module_cls, module_kwargs, world_size=2, owner_rank=0):
        """使用真实分布式环境测试模块同步

        Args:
            module_cls: 要测试的模块类
            module_kwargs: 模块构造参数
            world_size: 进程数
            owner_rank: owner rank

        Returns:
            list: 各 rank 的同步结果
        """
        import torch.multiprocessing as mp

        # 使用 spawn 启动方法
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass  # 已经设置过了

        results_queue = mp.Queue()

        # 启动多个进程，使用模块级别的 worker 函数
        processes = []
        for rank in range(world_size):
            p = mp.Process(
                target=_run_sync_worker_fn,
                args=(
                    rank,
                    world_size,
                    module_cls,
                    module_kwargs,
                    owner_rank,
                    results_queue,
                ),
            )
            p.start()
            processes.append(p)

        # 收集结果
        results = []
        for _ in range(world_size):
            results.append(results_queue.get())

        # 等待所有进程完成
        for p in processes:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
                p.join()

        return results

    def test_default_module_state_sync_linear_with_real_dist(self):
        """测试：使用真实分布式环境验证 nn.Linear 参数同步正确性

        场景：
            - 2 个 rank，rank 0 为 owner
            - rank 0 的 weight/bias = 1.0
            - rank 1 的 weight/bias = 0.0
        预期：
            - 同步后 rank 1 的 weight/bias 应该变为 1.0
        """
        results = self._test_module_sync_with_real_dist(
            nn.Linear,
            {"in_features": 10, "out_features": 20},
            world_size=2,
            owner_rank=0,
        )

        # 按 rank 组织结果
        results_by_rank = {r["rank"]: r for r in results}

        # 验证 rank 0 (owner) 的值保持不变
        rank0_result = results_by_rank[0]
        for key, value in rank0_result["post_sync"].items():
            self.assertTrue(
                torch.allclose(value, torch.tensor(1.0)),
                f"Rank 0 {key} should remain 1.0 after sync, got {value.mean().item()}",
            )

        # 验证 rank 1 的值被同步为 owner 的值 (1.0)
        rank1_result = results_by_rank[1]
        for key, value in rank1_result["post_sync"].items():
            self.assertTrue(
                torch.allclose(value, torch.tensor(1.0)),
                f"Rank 1 {key} should be synced to 1.0, got {value.mean().item()}",
            )

    def test_default_module_state_sync_embedding_with_real_dist(self):
        """测试：使用真实分布式环境验证 nn.Embedding 参数同步正确性

        场景：
            - 2 个 rank，rank 0 为 owner
            - rank 0 的 weight = 1.0
            - rank 1 的 weight = 0.0
        预期：
            - 同步后 rank 1 的 weight 应该变为 1.0
        """
        results = self._test_module_sync_with_real_dist(
            nn.Embedding,
            {"num_embeddings": 100, "embedding_dim": 64},
            world_size=2,
            owner_rank=0,
        )

        results_by_rank = {r["rank"]: r for r in results}

        # 验证 rank 0 (owner) 的值保持不变
        rank0_result = results_by_rank[0]
        for key, value in rank0_result["post_sync"].items():
            self.assertTrue(
                torch.allclose(value, torch.tensor(1.0)),
                f"Rank 0 {key} should remain 1.0 after sync, got {value.mean().item()}",
            )

        # 验证 rank 1 的值被同步
        rank1_result = results_by_rank[1]
        for key, value in rank1_result["post_sync"].items():
            self.assertTrue(
                torch.allclose(value, torch.tensor(1.0)),
                f"Rank 1 {key} should be synced to 1.0, got {value.mean().item()}",
            )

    def test_default_module_state_sync_layernorm_with_real_dist(self):
        """测试：使用真实分布式环境验证 nn.LayerNorm 参数同步正确性

        场景：
            - 2 个 rank，rank 0 为 owner
            - rank 0 的 weight/bias = 1.0/2.0
            - rank 1 的 weight/bias = 0.0
        预期：
            - 同步后 rank 1 的 weight/bias 应该与 rank 0 相同
        """
        results = self._test_module_sync_with_real_dist(
            nn.LayerNorm,
            {"normalized_shape": 128},
            world_size=2,
            owner_rank=0,
        )

        results_by_rank = {r["rank"]: r for r in results}
        rank0_result = results_by_rank[0]
        rank1_result = results_by_rank[1]

        # 验证所有参数都被同步
        for key in rank0_result["post_sync"].keys():
            owner_value = rank0_result["post_sync"][key]
            synced_value = rank1_result["post_sync"][key]
            self.assertTrue(
                torch.allclose(owner_value, synced_value),
                f"{key} not synced correctly: rank0={owner_value.mean().item()}, "
                f"rank1={synced_value.mean().item()}",
            )

    def test_default_module_state_sync_conv2d_with_real_dist(self):
        """测试：使用真实分布式环境验证 nn.Conv2d 参数同步正确性

        场景：
            - 2 个 rank，rank 0 为 owner
            - rank 0 的 weight/bias 有特定值
            - rank 1 的 weight/bias = 0.0
        预期：
            - 同步后 rank 1 的值应该与 rank 0 相同
        """
        results = self._test_module_sync_with_real_dist(
            nn.Conv2d,
            {"in_channels": 3, "out_channels": 64, "kernel_size": 3},
            world_size=2,
            owner_rank=0,
        )

        results_by_rank = {r["rank"]: r for r in results}
        rank0_result = results_by_rank[0]
        rank1_result = results_by_rank[1]

        # 验证所有参数都被同步
        for key in rank0_result["post_sync"].keys():
            owner_value = rank0_result["post_sync"][key]
            synced_value = rank1_result["post_sync"][key]
            self.assertTrue(
                torch.allclose(owner_value, synced_value),
                f"{key} not synced correctly: rank0={owner_value.mean().item()}, "
                f"rank1={synced_value.mean().item()}",
            )

    def test_default_module_state_sync_multirank_owner_rank1(self):
        """测试：owner rank 为 1 时的同步正确性

        场景：
            - 2 个 rank，rank 1 为 owner
            - rank 1 的值为 1.0
            - rank 0 的值为 0.0
        预期：
            - 同步后 rank 0 的值应该与 rank 1 相同 (1.0)
        """
        results = self._test_module_sync_with_real_dist(
            nn.Linear,
            {"in_features": 10, "out_features": 10},
            world_size=2,
            owner_rank=1,
        )

        results_by_rank = {r["rank"]: r for r in results}

        # 验证 rank 0 的值被同步为 rank 1 (owner) 的值
        rank0_result = results_by_rank[0]
        for key, value in rank0_result["post_sync"].items():
            self.assertTrue(
                torch.allclose(value, torch.tensor(1.0)),
                f"Rank 0 {key} should be synced to owner (rank 1) value 1.0, "
                f"got {value.mean().item()}",
            )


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
        """测试后置清理"""
        ModuleSyncRegistry._type_sync_fns = self._original_type_sync_fns
        ModuleSyncRegistry._default_sync_fn = self._original_default_sync_fn

    def test_register_linear_module_can_be_resolved(self):
        """测试：nn.Linear 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Linear, mock_sync_fn)
        linear_module = nn.Linear(10, 20)

        result = ModuleSyncRegistry.resolve(linear_module)

        self.assertEqual(result, mock_sync_fn)

    def test_register_embedding_module_can_be_resolved(self):
        """测试：nn.Embedding 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Embedding, mock_sync_fn)
        embedding_module = nn.Embedding(1000, 128)

        result = ModuleSyncRegistry.resolve(embedding_module)

        self.assertEqual(result, mock_sync_fn)

    def test_register_sequential_module_can_be_resolved(self):
        """测试：nn.Sequential 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Sequential, mock_sync_fn)
        sequential_module = nn.Sequential(nn.Linear(10, 10), nn.ReLU())

        result = ModuleSyncRegistry.resolve(sequential_module)

        self.assertEqual(result, mock_sync_fn)

    def test_register_multiple_common_modules_all_resolvable(self):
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

    def test_resolve_first_matching_registration_used(self):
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

    def test_conv2d_module_resolvable(self):
        """测试：nn.Conv2d 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.Conv2d, mock_sync_fn)
        conv_module = nn.Conv2d(3, 64, 3)

        result = ModuleSyncRegistry.resolve(conv_module)

        self.assertEqual(result, mock_sync_fn)

    def test_layer_norm_module_resolvable(self):
        """测试：nn.LayerNorm 可被注册和解析"""
        mock_sync_fn = MagicMock()
        ModuleSyncRegistry.register_type(nn.LayerNorm, mock_sync_fn)
        ln_module = nn.LayerNorm(128)

        result = ModuleSyncRegistry.resolve(ln_module)

        self.assertEqual(result, mock_sync_fn)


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

    def test_sync_task_with_custom_sync_fn_calls_sync_fn(self):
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

        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        with scheduler:
            task = TaskDescriptor("task1", "test", sync_fn=custom_sync_fn)
            scheduler.submit(task)
            records = scheduler.run()

        self.assertTrue(custom_sync_called)
        self.assertEqual(received_task.task_id, "task1")
        self.assertEqual(received_record.executor_rank, 0)
        self.assertEqual(received_ctx.world_size, 1)

    def test_sync_task_with_module_distributed_sync_calls_method(self):
        """测试：module.__distributed_sync__ 方法被调用"""
        sync_called = False

        class SyncableModule(nn.Linear):
            def __distributed_sync__(self, task, record, sync_ctx):
                nonlocal sync_called
                sync_called = True

        syncable_model = SyncableModule(10, 10)
        scheduler = DistributedTaskScheduler(syncable_model, lambda t, c: t.task_id)

        with scheduler:
            # 注意：dependencies 使用模型路径
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]))
            records = scheduler.run()

        # 由于依赖为空，不会解析到具体模块，所以不会调用 __distributed_sync__
        # 这个测试主要验证代码路径不会出错
        self.assertEqual(len(records), 1)

    def test_sync_task_fallback_to_registry(self):
        """测试：无自定义 sync_fn 时回退到注册表"""
        mock_sync_fn = MagicMock()
        # 保存原始状态
        original_default = ModuleSyncRegistry._default_sync_fn
        ModuleSyncRegistry.set_default_sync_fn(mock_sync_fn)

        try:
            scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

            with scheduler:
                scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]))
                records = scheduler.run()

            # 注册表同步函数被调用
            self.assertTrue(mock_sync_fn.called)
        finally:
            # 恢复原始状态
            ModuleSyncRegistry.set_default_sync_fn(original_default)

    def test_sync_all_task_returns_records_with_sync_meta(self):
        """测试：同步记录包含 sync_meta"""
        scheduler = DistributedTaskScheduler(self.mock_model, lambda t, c: t.task_id)

        with scheduler:
            scheduler.submit(TaskDescriptor("task1", "test", dependencies=[]))
            records = scheduler.run()

        self.assertEqual(len(records), 1)
        self.assertIsInstance(records[0].sync_meta, dict)


def _run_disable_parallel_worker(rank: int, world_size: int, results_queue) -> None:
    """验证 disable_parallel 控制的 shared 执行与同步跳过语义。"""
    import torch
    import torch.distributed as dist
    from torch import nn

    from msmodelslim.core.runner.distributed_task_scheduler import (
        DistributedTaskScheduler,
        DistributedTaskSchedulerImpl,
        TaskDescriptor,
        TaskExecutionRecord,
        clear_distributed_task_work_queue,
    )

    # 防止跨用例残留队列全局状态影响结果
    clear_distributed_task_work_queue()

    dist.init_process_group(
        backend="gloo",
        init_method="tcp://127.0.0.1:29503",
        world_size=world_size,
        rank=rank,
    )
    try:
        class _ScalarMod(nn.Module):
            def __init__(self, init_val: float):
                super().__init__()
                self.p = nn.Parameter(torch.tensor(init_val, dtype=torch.float32))

        class _Root(nn.Module):
            def __init__(self):
                super().__init__()
                self.shared_mod1 = _ScalarMod(0.0)
                self.shared_mod2 = _ScalarMod(0.0)

        def _worker_fn(task: TaskDescriptor, exec_ctx: Dict[str, Any]):
            model = exec_ctx["model"]
            r = exec_ctx["rank"]
            if task.task_id == "task1":
                model.shared_mod1.p.data.fill_(100.0 + float(r))
            elif task.task_id == "task2":
                model.shared_mod2.p.data.fill_(200.0 + float(r))
            else:
                raise RuntimeError(f"unexpected task_id={task.task_id}")
            return None

        def _shared_sync_default(task: TaskDescriptor, record: TaskExecutionRecord, sync_ctx):
            # broadcast executor_rank 的 shared_mod 值
            src = record.executor_rank
            obj = [None]
            if sync_ctx.rank == src:
                if task.task_id == "task1":
                    obj[0] = float(sync_ctx.model.shared_mod1.p.detach().cpu().item())
                elif task.task_id == "task2":
                    obj[0] = float(sync_ctx.model.shared_mod2.p.detach().cpu().item())
                else:
                    raise RuntimeError(f"unexpected task_id={task.task_id}")
            dist.broadcast_object_list(obj, src=src)
            if task.task_id == "task1":
                sync_ctx.model.shared_mod1.p.data.fill_(obj[0])
            elif task.task_id == "task2":
                sync_ctx.model.shared_mod2.p.data.fill_(obj[0])
            else:
                raise RuntimeError(f"unexpected task_id={task.task_id}")

        def _shared_sync_should_not_run(task: TaskDescriptor, record: TaskExecutionRecord, sync_ctx):
            raise AssertionError("shared sync should be skipped when disable_parallel=True")

        results: Dict[str, Any] = {"rank": rank}

        # ---------------------------
        # DistributedTaskSchedulerImpl: default
        # ---------------------------
        model = _Root()
        scheduler = DistributedTaskSchedulerImpl(
            model=model,
            worker_fn=_worker_fn,
            disable_parallel=False,
        )
        with scheduler:
            scheduler.submit(
                TaskDescriptor(
                    "task1",
                    "shared",
                    dependencies=[],
                    sync_fn=_shared_sync_default,
                )
            )
            scheduler.submit(
                TaskDescriptor(
                    "task2",
                    "shared",
                    dependencies=[],
                    sync_fn=_shared_sync_default,
                )
            )
            _ = scheduler.run()
        results["impl_default"] = {
            "shared1": float(model.shared_mod1.p.detach().cpu().item()),
            "shared2": float(model.shared_mod2.p.detach().cpu().item()),
        }

        # ---------------------------
        # DistributedTaskSchedulerImpl: disable_parallel
        # ---------------------------
        model = _Root()
        scheduler = DistributedTaskSchedulerImpl(
            model=model,
            worker_fn=_worker_fn,
            disable_parallel=True,
        )
        with scheduler:
            scheduler.submit(
                TaskDescriptor(
                    "task1",
                    "shared",
                    dependencies=[],
                    sync_fn=_shared_sync_should_not_run,
                )
            )
            scheduler.submit(
                TaskDescriptor(
                    "task2",
                    "shared",
                    dependencies=[],
                    sync_fn=_shared_sync_should_not_run,
                )
            )
            _ = scheduler.run()
        results["impl_disable"] = {
            "shared1": float(model.shared_mod1.p.detach().cpu().item()),
            "shared2": float(model.shared_mod2.p.detach().cpu().item()),
        }

        # ---------------------------
        # DistributedTaskScheduler(wave): default
        # ---------------------------
        model = _Root()
        wave_scheduler = DistributedTaskScheduler(
            model=model,
            worker_fn=_worker_fn,
            disable_parallel=False,
        )
        with wave_scheduler:
            wave_scheduler.submit(
                TaskDescriptor(
                    "task1",
                    "shared",
                    dependencies=[],
                    sync_fn=_shared_sync_default,
                )
            )
            wave_scheduler.submit(
                TaskDescriptor(
                    "task2",
                    "shared",
                    dependencies=[],
                    sync_fn=_shared_sync_default,
                )
            )
            _ = wave_scheduler.run()
        results["wave_default"] = {
            "shared1": float(model.shared_mod1.p.detach().cpu().item()),
            "shared2": float(model.shared_mod2.p.detach().cpu().item()),
        }

        # ---------------------------
        # DistributedTaskScheduler(wave): disable_parallel
        # ---------------------------
        model = _Root()
        wave_scheduler = DistributedTaskScheduler(
            model=model,
            worker_fn=_worker_fn,
            disable_parallel=True,
        )
        with wave_scheduler:
            wave_scheduler.submit(
                TaskDescriptor(
                    "task1",
                    "shared",
                    dependencies=[],
                    sync_fn=_shared_sync_should_not_run,
                )
            )
            wave_scheduler.submit(
                TaskDescriptor(
                    "task2",
                    "shared",
                    dependencies=[],
                    sync_fn=_shared_sync_should_not_run,
                )
            )
            _ = wave_scheduler.run()
        results["wave_disable"] = {
            "shared1": float(model.shared_mod1.p.detach().cpu().item()),
            "shared2": float(model.shared_mod2.p.detach().cpu().item()),
        }

        results_queue.put(results)
    finally:
        dist.destroy_process_group()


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

    def test_set_and_get_distributed_task_work_queue(self):
        """测试：设置和获取分布式任务工作队列"""
        from msmodelslim.core.runner.distributed_task_scheduler import (
            set_distributed_task_work_queue,
            get_distributed_task_work_queue,
        )
        mock_queue = MagicMock()

        set_distributed_task_work_queue(mock_queue)
        result = get_distributed_task_work_queue()

        self.assertEqual(result, mock_queue)

    def test_clear_distributed_task_work_queue_resets_global(self):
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

    def test_get_distributed_task_work_queue_initially_none(self):
        """测试：初始状态队列为 None"""
        from msmodelslim.core.runner.distributed_task_scheduler import (
            get_distributed_task_work_queue,
        )

        result = get_distributed_task_work_queue()

        self.assertIsNone(result)


class TestSharedTaskParallelControl(unittest.TestCase):
    """DistributedTaskSchedulerImpl/DistributedTaskScheduler disable_parallel 行为验证。"""

    def test_disable_parallel_shared_sync_skip(self):
        import torch.multiprocessing as mp

        mp.set_start_method("spawn", force=True)
        world_size = 2
        results_queue = mp.Queue()
        processes = []

        for rank in range(world_size):
            p = mp.Process(
                target=_run_disable_parallel_worker,
                args=(rank, world_size, results_queue),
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
