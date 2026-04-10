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
DTS 性能语义单测：

- **单进程 + mock perf_counter**：仅单卡 ``world_size==1`` 语义（耗时汇总 / 日志字段），**不算并行测试**。
- **多进程并行**：``dts_distributed_spawn.run_distributed_spawn``（``torch.multiprocessing.spawn``）
  +子进程 ``gloo``（``file://``），两 rank 走 ``world_size>1`` 的 ``run()``。
"""

import os
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch.nn as nn

from msmodelslim.core.runner import distributed_task_scheduler as dts_mod
from msmodelslim.core.runner.distributed_task_scheduler import _DtsSingleWaveScheduler

from test.cases.core.runner.dts_distributed_spawn import run_distributed_spawn, spawn_queue
from test.cases.core.runner.test_dts_scheduler_test_workers import _run_dts_multirank_perf_worker


def _perf_counter_sequence(exec_deltas, sync_deltas, *, extra_wall_s: float = 0.0):
    """按 ``run()`` 内 ``perf_counter`` 调用顺序生成返回值。

    含：``run()`` 入口墙钟起点、各任务执行/同步段、收尾墙钟（用于 ``T_run``）。
    ``extra_wall_s`` 加在最后一次同步结束之后，模拟调度等额外开销。
    """
    assert len(exec_deltas) == len(sync_deltas), "exec/sync 任务数必须一致"
    vals = []
    t_wall0 = 0.0
    vals.append(t_wall0)
    t = t_wall0
    for e in exec_deltas:
        vals.append(t)
        t += float(e)
        vals.append(t)
    for s in sync_deltas:
        vals.append(t)
        t += float(s)
        vals.append(t)
    vals.append(t + float(extra_wall_s))
    return vals


class TestDtsPerformanceExecVsSync(unittest.TestCase):
    """构造 exec_time 与 sync_time 的相对关系，验证 exec_over_sync 语义。"""

    def test_when_sync_much_less_than_exec_ratio_gt_one(self):
        """同步 << 执行：汇总 exec/sync 比值 > 1，不应触发「不适合并行」类提示。"""
        model = nn.Linear(2, 2)
        seq = _perf_counter_sequence([80.0], [0.05])
        mock_log = MagicMock()
        with patch.object(dts_mod.time, "perf_counter", side_effect=seq):
            with patch.object(dts_mod, "get_logger", return_value=mock_log):
                with _DtsSingleWaveScheduler(model) as sch:
                    sch.submit(lambda: None, dependencies=[])
                    records = sch.run()

        self.assertEqual(len(records), 1)
        self.assertAlmostEqual(records[0].exec_time_s, 80.0, places=5)
        self.assertAlmostEqual(records[0].sync_time_s, 0.05, places=5)
        total_exec = sum(r.exec_time_s for r in records)
        total_sync = sum(r.sync_time_s for r in records)
        self.assertGreater(total_sync, 0.0)
        ratio = total_exec / total_sync
        self.assertGreater(ratio, 1.0)
        not_suitable = [
            c for c in mock_log.debug.call_args_list if c.args and "not suitable for parallel" in c.args[0]
        ]
        self.assertEqual(len(not_suitable), 0)

    def test_when_sync_ge_exec_ratio_le_one_triggers_debug_branch(self):
        """同步 >= 执行：exec_over_sync <= 1 时应打 debug「不适合并行」日志。"""
        model = nn.Linear(2, 2)
        seq = _perf_counter_sequence([2.0], [8.0])
        mock_log = MagicMock()
        with patch.object(dts_mod.time, "perf_counter", side_effect=seq):
            with patch.object(dts_mod, "get_logger", return_value=mock_log):
                with _DtsSingleWaveScheduler(model) as sch:
                    sch.submit(lambda: None, dependencies=[])
                    records = sch.run()

        self.assertEqual(len(records), 1)
        self.assertAlmostEqual(records[0].exec_time_s, 2.0, places=5)
        self.assertAlmostEqual(records[0].sync_time_s, 8.0, places=5)
        total_exec = sum(r.exec_time_s for r in records)
        total_sync = sum(r.sync_time_s for r in records)
        self.assertLessEqual(total_exec / total_sync, 1.0)

        not_suitable_calls = [
            c
            for c in mock_log.debug.call_args_list
            if c.args and "not suitable for parallel" in c.args[0]
        ]
        self.assertEqual(
            len(not_suitable_calls),
            1,
            "应在 total_sync>0 且 exec/sync<=1 时输出 DTS not suitable for parallel debug",
        )

    def test_multi_task_when_sync_much_less_than_exec(self):
        """多任务：同步总耗时仍远小于执行总耗时。"""
        model = nn.Linear(2, 2)
        seq = _perf_counter_sequence([30.0, 30.0], [0.01, 0.01])
        mock_log = MagicMock()
        with patch.object(dts_mod.time, "perf_counter", side_effect=seq):
            with patch.object(dts_mod, "get_logger", return_value=mock_log):
                with _DtsSingleWaveScheduler(model) as sch:
                    sch.submit(lambda: None, dependencies=[])
                    sch.submit(lambda: None, dependencies=[])
                    records = sch.run()

        self.assertEqual(len(records), 2)
        self.assertAlmostEqual(sum(r.exec_time_s for r in records), 60.0, places=5)
        self.assertAlmostEqual(sum(r.sync_time_s for r in records), 0.02, places=5)
        self.assertGreater(sum(r.exec_time_s for r in records) / sum(r.sync_time_s for r in records), 1.0)
        not_suitable = [
            c for c in mock_log.debug.call_args_list if c.args and "not suitable for parallel" in c.args[0]
        ]
        self.assertEqual(len(not_suitable), 0)

    def test_multi_task_when_sync_dominates(self):
        """多任务：同步总耗时大于等于执行总耗时。"""
        model = nn.Linear(2, 2)
        seq = _perf_counter_sequence([1.0, 1.0], [3.0, 3.0])
        mock_log = MagicMock()
        with patch.object(dts_mod.time, "perf_counter", side_effect=seq):
            with patch.object(dts_mod, "get_logger", return_value=mock_log):
                with _DtsSingleWaveScheduler(model) as sch:
                    sch.submit(lambda: None, dependencies=[])
                    sch.submit(lambda: None, dependencies=[])
                    records = sch.run()

        total_exec = sum(r.exec_time_s for r in records)
        total_sync = sum(r.sync_time_s for r in records)
        self.assertEqual(total_exec, 2.0)
        self.assertEqual(total_sync, 6.0)
        self.assertLessEqual(total_exec / total_sync, 1.0)
        not_suitable = [
            c for c in mock_log.debug.call_args_list if c.args and "not suitable for parallel" in c.args[0]
        ]
        self.assertEqual(len(not_suitable), 1)

    def test_single_rank_run_does_not_emit_speedup_ratio_info(self):
        """单卡（world_size==1）不打印加速比 INFO（仅多卡且未 disable_parallel 时有意义）。"""
        model = nn.Linear(2, 2)
        seq = _perf_counter_sequence([10.0, 10.0], [1.0, 1.0], extra_wall_s=0.0)
        mock_log = MagicMock()
        with patch.object(dts_mod.time, "perf_counter", side_effect=seq):
            with patch.object(dts_mod, "get_logger", return_value=mock_log):
                with _DtsSingleWaveScheduler(model) as sch:
                    sch.submit(lambda: None, dependencies=[])
                    sch.submit(lambda: None, dependencies=[])
                    _ = sch.run()

        speedup_calls = [
            c
            for c in mock_log.info.call_args_list
            if c.args
            and (
                "DTS speedup ratio (T_run / sum(task_exec))" in c.args[0]
                or "DTS speedup ratio skipped" in c.args[0]
            )
        ]
        self.assertEqual(len(speedup_calls), 0)


def _launch_two_rank_perf_workers(
    *,
    num_tasks: int,
    exec_sleep_s: float,
    sync_sleep_s: float,
    use_work_queue: bool,
    timeout_s: float = 120.0,
):
    """``torch.multiprocessing.spawn`` 启动 2 进程跑 DTS，返回两 rank 的结果 dict（已按 rank 排序）。"""
    work_queue = spawn_queue() if use_work_queue else None
    results_queue = spawn_queue()
    run_distributed_spawn(
        2,
        _run_dts_multirank_perf_worker,
        (
            work_queue,
            results_queue,
            num_tasks,
            exec_sleep_s,
            sync_sleep_s,
            use_work_queue,
        ),
        init_dir_prefix="dts_perf_gloo_",
    )

    raw = [results_queue.get(timeout=timeout_s) for _ in range(2)]
    for r in raw:
        if not r.get("ok", True):
            raise AssertionError(f"DTS perf worker rank {r.get('rank')} failed:\n{r.get('error', r)}")

    return sorted(raw, key=lambda x: int(x["rank"]))


class TestDtsPerformanceMultiprocessParallelPath(unittest.TestCase):
    """真实双进程 gloo：必须命中多 rank 调度与（可选）共享队列抢跑。"""

    def test_multiprocess_shared_queue_uses_both_ranks_as_executors(self):
        """注入共享队列时，4 个 sleep 任务应在两 rank 上都有 executor（动态抢跑）。"""
        results = _launch_two_rank_perf_workers(
            num_tasks=4,
            exec_sleep_s=0.06,
            sync_sleep_s=0.0,
            use_work_queue=True,
        )
        ex0 = results[0]["executors"]
        self.assertEqual(ex0, results[1]["executors"])
        self.assertEqual(len(ex0), 4)
        self.assertEqual(set(ex0), {0, 1}, "两 rank 都应执行过任务，否则未覆盖队列并行路径")

    def test_multiprocess_wall_time_faster_than_serial_stacked_exec(self):
        """双 rank + 队列：本 rank 墙钟应明显短于各任务 exec 串行叠加（Σ exec_time）。"""
        exec_s = 0.07
        results = _launch_two_rank_perf_workers(
            num_tasks=4,
            exec_sleep_s=exec_s,
            sync_sleep_s=0.0,
            use_work_queue=True,
        )
        sum_exec = results[0]["sum_exec"]
        self.assertGreaterEqual(sum_exec, 4 * exec_s * 0.85)
        for r in results:
            # 理想下最慢 rank 约 ceil(4/2)*exec_s；放宽给 gloo / 调度开销
            self.assertLess(
                r["t_run"],
                sum_exec * 0.92,
                msg="并行执行应使墙钟显著低于「全部任务 exec 串行堆叠」；"
                f"rank={r['rank']} t_run={r['t_run']:.4f} sum_exec={sum_exec:.4f}",
            )

    def test_multiprocess_when_sync_dominates_exec_over_sync_le_one(self):
        """多 rank + 轻量执行 + 重同步：各 rank 汇总应满足 exec 总耗时不大于 sync 总耗时。"""
        results = _launch_two_rank_perf_workers(
            num_tasks=3,
            exec_sleep_s=0.02,
            sync_sleep_s=0.07,
            use_work_queue=True,
        )
        for r in results:
            se = float(r["sum_exec"])
            ss = float(r["sum_sync"])
            self.assertGreater(ss, 0.0)
            self.assertLessEqual(se / ss, 1.0 + 1e-6)

    def test_multiprocess_static_round_robin_without_shared_queue(self):
        """无共享队列时仍为双 rank 并行语义：任务 i 由 ``i %% world_size`` 固定 owner 执行。"""
        results = _launch_two_rank_perf_workers(
            num_tasks=4,
            exec_sleep_s=0.02,
            sync_sleep_s=0.0,
            use_work_queue=False,
        )
        self.assertEqual(results[0]["executors"], [0, 1, 0, 1])


if __name__ == "__main__":
    unittest.main()
