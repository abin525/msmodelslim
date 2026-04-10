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
    - _must_start_new_wave 冲突与 parallel 判定
    - submit 分波逻辑
    - 单卡场景下的基本执行流程
"""

import unittest
import random
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import torch
import torch.nn as nn

from msmodelslim.core.runner.distributed_task_scheduler import (
    DistributedTaskScheduler,
    _DtsMultiRankParallelWaveScheduler,
    _DtsSequtentialWaveScheduler,
)
from msmodelslim.utils.exception import SchemaValidateError

from test.cases.core.runner.dts_test_utils import build_dts_dependency_mock_model


class TestDistributedTaskScheduler(unittest.TestCase):
    """DistributedTaskScheduler 单元测试"""

    def setUp(self):
        """测试前置准备"""
        self.mock_model = build_dts_dependency_mock_model()
        self.executed_payloads: List[str] = []

        def mock_worker_fn(payload: Any) -> str:
            """模拟任务执行，记录执行的 payload（无 exec_ctx 注入）"""
            self.executed_payloads.append(str(payload))
            return f"result_{payload}"

        self.mock_worker_fn = mock_worker_fn

    def test_must_start_new_wave_true_when_first_task(self):
        """测试：第一个任务应开启新波次"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        self.assertTrue(scheduler._must_start_new_wave(["module1"], True))

    def test_must_start_new_wave_false_when_no_dependency_overlap(self):
        """测试：无依赖冲突且 parallel 一致时可并入当前波次"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=["module1", "module2"])
        self.assertFalse(scheduler._must_start_new_wave(["module3"], True))

    def test_must_start_new_wave_true_when_dependency_overlap_exists(self):
        """测试：依赖冲突时开启新波次"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=["module1", "module2"])
        self.assertTrue(scheduler._must_start_new_wave(["module1", "module3"], True))

    def test_must_start_new_wave_true_when_dependency_has_prefix_conflict(self):
        """测试：前缀依赖也视为冲突"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=["model.layers.0.self_attn"])
        self.assertTrue(scheduler._must_start_new_wave(["model.layers.0.self_attn.q_proj"], True))

        scheduler2 = DistributedTaskScheduler(self.mock_model)
        scheduler2.submit(self.mock_worker_fn, args=("task_deep",), dependencies=["model.layers.0.self_attn.q_proj"])
        self.assertTrue(scheduler2._must_start_new_wave(["model.layers.0.self_attn"], True))

    def test_dependencies_conflict_detects_subtree_prefix_with_trie(self):
        """测试：前缀树可识别“新路径是当前wave父路径”场景。"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=["model.layers.0.self_attn.q_proj"])
        self.assertTrue(scheduler._dependencies_conflict_with_current_wave(["model.layers.0.self_attn"]))

    def test_dependency_conflicts_supports_equal_and_parent_child_cases(self):
        """测试：同路径、父子路径、无关路径的冲突判定。"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        self.assertTrue(scheduler._dependency_conflicts("a.b", "a.b"))
        self.assertTrue(scheduler._dependency_conflicts("a.b", "a.b.c"))
        self.assertTrue(scheduler._dependency_conflicts("a.b.c", "a.b"))
        self.assertFalse(scheduler._dependency_conflicts("a.b", "a.c"))

    def test_dependency_conflicts_normalizes_whitespace_and_dots(self):
        """测试：前后空格/点号规范化后仍可正确判定。"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        self.assertTrue(scheduler._dependency_conflicts("  .a.b.  ", "a.b"))
        self.assertTrue(scheduler._dependency_conflicts("a.b.c", " .a.b "))
        self.assertFalse(scheduler._dependency_conflicts("  ", "a.b"))
        self.assertFalse(scheduler._dependency_conflicts("", ""))

    def test_dependencies_conflict_with_current_wave_multi_dependency_input(self):
        """测试：输入 deps 列表中任一元素冲突即返回 True。"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=["model.layers.0.self_attn"])
        # 前两个无冲突，第三个冲突（前缀关系）
        self.assertTrue(
            scheduler._dependencies_conflict_with_current_wave(
                ["model.layers.1.mlp", "model.norm", "model.layers.0.self_attn.q_proj"]
            )
        )
        self.assertFalse(
            scheduler._dependencies_conflict_with_current_wave(
                ["model.layers.1.mlp", "model.layers.2.mlp", "model.embed_tokens"]
            )
        )

    def test_must_start_new_wave_true_when_parallel_changes(self):
        """测试：依赖无交集但 parallel 与当前波次不一致时也应分波"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=["m1"], parallel=True)
        self.assertTrue(scheduler._must_start_new_wave(["m2"], False))

    def test_submit_splits_waves_when_parallel_changes_disjoint_deps(self):
        """分波：deps 不冲突但 parallel 不同 → 两波"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        with scheduler:
            scheduler.submit(self.mock_worker_fn, args=("a",), dependencies=["m1"], parallel=True)
            scheduler.submit(self.mock_worker_fn, args=("b",), dependencies=["m2"], parallel=False)
        self.assertEqual(len(scheduler._waves), 2)
        # 单卡/未初始化 dist 下并行 wave 不可构造，分流应落到串行 wave
        self.assertIsInstance(scheduler._waves[0], _DtsSequtentialWaveScheduler)
        self.assertIsInstance(scheduler._waves[1], _DtsSequtentialWaveScheduler)

    def test_scheduler_disable_parallel_coerces_to_local_wave(self):
        """调度器级 disable_parallel=True 时默认 submit 仍落本地波次且 spec 中 parallel 为 False"""
        scheduler = DistributedTaskScheduler(self.mock_model, disable_parallel=True)
        with scheduler:
            scheduler.submit(self.mock_worker_fn, args=("a",), dependencies=["m1"])
        self.assertEqual(len(scheduler._waves), 1)
        self.assertIsInstance(scheduler._waves[0], _DtsSequtentialWaveScheduler)
        self.assertFalse(scheduler._waves[0]._tasks[0].spec.parallel)

    def test_submit_creates_expected_waves_when_dependencies_conflict_across_tasks(self):
        """测试：submit 方法正确创建波次"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # Wave 0: task1 和 task2 无冲突
            scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=["m1"])
            scheduler.submit(self.mock_worker_fn, args=("task2",), dependencies=["m2"])

            # task3 与 Wave 0 冲突（m1），创建 Wave 1
            scheduler.submit(self.mock_worker_fn, args=("task3",), dependencies=["m1", "m3"])

            # task4 与 Wave 1 无冲突（m2 不在 Wave 1 合集中），加入 Wave 1
            scheduler.submit(self.mock_worker_fn, args=("task4",), dependencies=["m2", "m4"])

            # task5 与 Wave 1 冲突（m3），创建 Wave 2
            scheduler.submit(self.mock_worker_fn, args=("task5",), dependencies=["m3", "m5"])

        # 验证波次数量
        self.assertEqual(len(scheduler._waves), 3)

        # 验证每个波次的任务数量
        self.assertEqual(len(scheduler._waves[0]._tasks), 2)  # Wave 0: task1, task2
        self.assertEqual(len(scheduler._waves[1]._tasks), 2)  # Wave 1: task3, task4
        self.assertEqual(len(scheduler._waves[2]._tasks), 1)  # Wave 2: task5

        # 验证每个波次的 deps 合集
        self.assertEqual(scheduler._waves[0]._tasks[0].spec.dependencies, ["m1"])
        self.assertEqual(scheduler._waves[0]._tasks[1].spec.dependencies, ["m2"])
        self.assertEqual(scheduler._waves[1]._tasks[0].spec.dependencies, ["m1", "m3"])
        self.assertEqual(scheduler._waves[1]._tasks[1].spec.dependencies, ["m2", "m4"])

    def test_submit_raises_when_scheduler_closed(self):
        """测试：向已关闭的 scheduler 提交任务应报错"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=["m1"])

        # 退出 with 块后 scheduler 已关闭
        with self.assertRaises(RuntimeError) as context:
            scheduler.submit(self.mock_worker_fn, args=("task2",), dependencies=["m2"])

        self.assertIn("closed", str(context.exception).lower())

    def test_submit_raises_when_dependency_path_not_under_model(self):
        """测试：非法 ``dependencies`` 在 submit 阶段即失败。"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        fn = lambda: None
        with scheduler:
            with self.assertRaises(SchemaValidateError) as ctx:
                scheduler.submit(fn, dependencies=["no_such_submodule"])
        self.assertIn("invalid dependency path", str(ctx.exception).lower())

    def test_run_executes_all_tasks_when_single_rank(self):
        """测试：单卡场景下的基本执行流程（使用空依赖避免模块解析）"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # 使用空依赖列表，分波逻辑仍能工作（空集与空集无交集）
            scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=[])
            scheduler.submit(self.mock_worker_fn, args=("task2",), dependencies=[])
            scheduler.submit(self.mock_worker_fn, args=("task3",), dependencies=[])

            records = scheduler.run()

        # 验证执行记录
        self.assertEqual(len(records), 3)
        # task_id 由 DTS 内部生成（单波次 w0_ 前缀 + 顺序号）
        self.assertEqual([r.task_id for r in records], ["w0_t0", "w0_t1", "w0_t2"])
        self.assertEqual([r.submit_index for r in records], [0, 1, 2])

        # 验证所有任务都被执行
        self.assertEqual(sorted(self.executed_payloads), ["task1", "task2", "task3"])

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
        scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=["m1", "m2"])
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(scheduler._current_wave_deps, {"m1", "m2"})

        # 提交无冲突任务，加入同一波次
        scheduler.submit(self.mock_worker_fn, args=("task2",), dependencies=["m3"])
        self.assertEqual(len(scheduler._waves), 1)
        self.assertEqual(scheduler._current_wave_deps, {"m1", "m2", "m3"})

        # 提交有冲突任务，创建新波次
        scheduler.submit(self.mock_worker_fn, args=("task3",), dependencies=["m1"])
        self.assertEqual(len(scheduler._waves), 2)
        self.assertEqual(scheduler._current_wave_deps, {"m1"})  # 重置为新波次的 deps

    def test_submit_puts_tasks_in_same_wave_when_dependencies_empty(self):
        """测试：空依赖列表的任务处理"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        with scheduler:
            # 第一个任务空依赖
            scheduler.submit(self.mock_worker_fn, args=("task1",), dependencies=[])
            # 第二个任务也是空依赖，与第一个无交集（都是空集）
            scheduler.submit(self.mock_worker_fn, args=("task2",), dependencies=[])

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
                scheduler.submit(self.mock_worker_fn, args=(f"quantize_layer{i}_q",), dependencies=[f"layer.{i}.q_proj"],
                )
                scheduler.submit(self.mock_worker_fn, args=(f"quantize_layer{i}_k",), dependencies=[f"layer.{i}.k_proj"],
                )

            # layer0.q_proj 已在 Wave 0，冲突，创建 Wave 1
            scheduler.submit(self.mock_worker_fn, args=("smooth_layer0_q",), dependencies=["layer.0.q_proj", "layer.0.o_proj"],
            )

            # layer0.k_proj 在 Wave 0 但不在 Wave 1，加入 Wave 1
            scheduler.submit(self.mock_worker_fn, args=("smooth_layer0_k",), dependencies=["layer.0.k_proj", "layer.0.v_proj"],
            )

            # layer0.o_proj 已在 Wave 1，冲突，创建 Wave 2
            scheduler.submit(self.mock_worker_fn, args=("rotate_layer0_o",), dependencies=["layer.0.o_proj"],
            )

        # 验证波次分布
        self.assertEqual(len(scheduler._waves), 3)
        self.assertEqual(len(scheduler._waves[0]._tasks), 8)  # 8 个量化任务
        self.assertEqual(len(scheduler._waves[1]._tasks), 2)  # 2 个平滑任务
        self.assertEqual(len(scheduler._waves[2]._tasks), 1)  # 1 个旋转任务

    def test_submit_splits_waves_in_mixed_prefix_and_parallel_scenario(self):
        """测试：复杂混合场景（依赖前缀冲突 + parallel 切换）的分波结果。"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        with scheduler:
            # Wave0 (parallel=True): 两个无冲突任务
            scheduler.submit(self.mock_worker_fn, args=("t1",), dependencies=["model.layers.0.self_attn"], parallel=True)
            scheduler.submit(self.mock_worker_fn, args=("t2",), dependencies=["layer.1.q_proj"], parallel=True)

            # Wave1 (parallel=True): 与 Wave0 前缀冲突（...q_proj vs ...self_attn）
            scheduler.submit(
                self.mock_worker_fn,
                args=("t3",),
                dependencies=["model.layers.0.self_attn.q_proj"],
                parallel=True,
            )

            # Wave2 (parallel=False): parallel 切换触发新波
            scheduler.submit(self.mock_worker_fn, args=("t4",), dependencies=["layer.2.q_proj"], parallel=False)
            scheduler.submit(self.mock_worker_fn, args=("t5",), dependencies=["layer.3.q_proj"], parallel=False)

            # Wave3 (parallel=True): parallel 再切换触发新波（依赖无冲突也要分波）
            scheduler.submit(self.mock_worker_fn, args=("t6",), dependencies=["layer.0"], parallel=True)

            # Wave4 (parallel=True): 与 Wave3 前缀冲突（layer.0.q_proj vs layer.0）
            scheduler.submit(self.mock_worker_fn, args=("t7",), dependencies=["layer.0.q_proj"], parallel=True)

        self.assertEqual(len(scheduler._waves), 5)
        self.assertEqual([len(w._tasks) for w in scheduler._waves], [2, 1, 2, 1, 1])

    def test_submit_splits_waves_in_mixed_parent_child_and_disjoint_batches(self):
        """测试：父子冲突与批量无冲突任务混合提交时的分波稳定性。"""
        scheduler = DistributedTaskScheduler(self.mock_model)
        with scheduler:
            # Wave0
            scheduler.submit(self.mock_worker_fn, args=("w0_1",), dependencies=["model.layers.0.self_attn.q_proj"], parallel=True)
            scheduler.submit(self.mock_worker_fn, args=("w0_2",), dependencies=["layer.1.q_proj"], parallel=True)
            scheduler.submit(self.mock_worker_fn, args=("w0_3",), dependencies=["layer.2.q_proj"], parallel=True)

            # Wave1: 与 wave0 父子冲突（...self_attn 与 ...self_attn.q_proj）
            scheduler.submit(self.mock_worker_fn, args=("w1_1",), dependencies=["model.layers.0.self_attn"], parallel=True)
            scheduler.submit(self.mock_worker_fn, args=("w1_2",), dependencies=["layer.3.q_proj"], parallel=True)

            # Wave2: parallel=False
            scheduler.submit(self.mock_worker_fn, args=("w2_1",), dependencies=["layer.2.k_proj"], parallel=False)
            scheduler.submit(self.mock_worker_fn, args=("w2_2",), dependencies=["layer.3.k_proj"], parallel=False)

            # Wave3: 回到 parallel=True，且与 Wave2 无关
            scheduler.submit(self.mock_worker_fn, args=("w3_1",), dependencies=["module1"], parallel=True)
            scheduler.submit(self.mock_worker_fn, args=("w3_2",), dependencies=["module2"], parallel=True)

        self.assertEqual(len(scheduler._waves), 4)
        self.assertEqual([len(w._tasks) for w in scheduler._waves], [3, 2, 2, 2])

    def test_dependencies_conflict_matches_baseline_in_seeded_random_cases(self):
        """压力测试：固定随机种子下，Trie 冲突判定应与基线双循环判定一致。"""
        scheduler = DistributedTaskScheduler(self.mock_model)

        seed = 20260410
        rng = random.Random(seed)
        dep_pool = [
            "model.layers.0.self_attn",
            "model.layers.0.self_attn.q_proj",
            "layer.0",
            "layer.0.q_proj",
            "layer.0.k_proj",
            "layer.1.q_proj",
            "layer.1.k_proj",
            "layer.2.q_proj",
            "layer.3.q_proj",
            "module1",
            "module2",
            "m1",
            "m2",
        ]

        with scheduler:
            # 构造当前 wave 的依赖集合（全部合法路径）
            for idx in range(10):
                scheduler.submit(
                    self.mock_worker_fn,
                    args=(f"seeded_base_{idx}",),
                    dependencies=[rng.choice(dep_pool)],
                    parallel=True,
                )

        def baseline_conflict(new_deps: List[str]) -> bool:
            for d in new_deps:
                for existing in scheduler._current_wave_deps:
                    if scheduler._dependency_conflicts(d, existing):
                        return True
            return False

        # 多组随机样本，覆盖单依赖与多依赖组合
        for case_idx in range(120):
            k = rng.randint(1, 4)
            sample = [rng.choice(dep_pool) for _ in range(k)]
            with self.subTest(case_idx=case_idx, deps=sample):
                self.assertEqual(
                    scheduler._dependencies_conflict_with_current_wave(sample),
                    baseline_conflict(sample),
                )


