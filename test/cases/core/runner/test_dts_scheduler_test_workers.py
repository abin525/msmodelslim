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

import os
import unittest
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

# 多进程 spawn 会在子进程重新 import 本模块；部分环境装了 torch_npu 但缺少运行时库时，
# torch 的 device backend auto-load 会导致 import torch 直接失败。这里统一关闭自动加载。
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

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
    init_file_abs: str,
):
    """分布式同步测试的 worker 函数（模块级别，用于 multiprocessing spawn）

    Args:
        rank: 当前进程 rank
        world_size: 总进程数
        module_cls: 要测试的模块类 (nn.Linear, nn.Embedding 等)
        module_kwargs: 模块构造参数
        owner_rank: owner rank (执行同步的 rank)
        results_queue: 用于返回结果的队列
        init_file_abs: ``file://`` 共享初始化文件的绝对路径（父进程在空目录下预留，避免 TCP 端口竞态）
    """
    import traceback

    import torch
    from torch import distributed as dist

    from msmodelslim.core.runner.distributed_task_scheduler import (
        _default_module_state_sync,
    )

    init_url = "file://" + init_file_abs.replace("\\", "/")
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=init_url,
            world_size=world_size,
            rank=rank,
        )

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
        task = TaskDescriptor(task_id="task1")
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

        results_queue.put(
            {
                "ok": True,
                "rank": rank,
                "pre_sync": pre_sync_values,
                "post_sync": post_sync_values,
                "module_type": module_cls.__name__,
            }
        )
    except Exception:
        try:
            results_queue.put(
                {
                    "ok": False,
                    "rank": rank,
                    "error": traceback.format_exc(),
                }
            )
        except Exception:
            pass
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()



def _run_disable_parallel_worker(rank: int, world_size: int, results_queue, master_port: int) -> None:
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
        init_method=f"tcp://127.0.0.1:{master_port}",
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
            slot = int((task.payload or {}).get("slot", -1))
            if slot == 1:
                model.shared_mod1.p.data.fill_(100.0 + float(r))
            elif slot == 2:
                model.shared_mod2.p.data.fill_(200.0 + float(r))
            else:
                raise RuntimeError(f"unexpected task payload slot={slot} task_id={task.task_id}")
            return None

        def _shared_sync_default(task: TaskDescriptor, record: TaskExecutionRecord, sync_ctx):
            # broadcast executor_rank 的 shared_mod 值
            src = record.executor_rank
            obj = [None]
            if sync_ctx.rank == src:
                slot = int((task.payload or {}).get("slot", -1))
                if slot == 1:
                    obj[0] = float(sync_ctx.model.shared_mod1.p.detach().cpu().item())
                elif slot == 2:
                    obj[0] = float(sync_ctx.model.shared_mod2.p.detach().cpu().item())
                else:
                    raise RuntimeError(f"unexpected task payload slot={slot} task_id={task.task_id}")
            dist.broadcast_object_list(obj, src=src)
            slot = int((task.payload or {}).get("slot", -1))
            if slot == 1:
                sync_ctx.model.shared_mod1.p.data.fill_(obj[0])
            elif slot == 2:
                sync_ctx.model.shared_mod2.p.data.fill_(obj[0])
            else:
                raise RuntimeError(f"unexpected task payload slot={slot} task_id={task.task_id}")

        def _shared_sync_should_not_run(task: TaskDescriptor, record: TaskExecutionRecord, sync_ctx):
            raise AssertionError("shared sync should be skipped when disable_parallel=True")

        results: Dict[str, Any] = {"rank": rank}

        # ---------------------------
        # DistributedTaskSchedulerImpl: default
        # ---------------------------
        model = _Root()
        scheduler = DistributedTaskSchedulerImpl(
            model=model,
            disable_parallel=False,
        )
        with scheduler:
            scheduler.submit(
                TaskDescriptor(
                    task_id="task1",
                    payload={"slot": 1},
                    dependencies=[],
                ),
                worker_fn=_worker_fn,
                sync_fn=_shared_sync_default,
            )
            scheduler.submit(
                TaskDescriptor(
                    task_id="task2",
                    payload={"slot": 2},
                    dependencies=[],
                ),
                worker_fn=_worker_fn,
                sync_fn=_shared_sync_default,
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
            disable_parallel=True,
        )
        with scheduler:
            scheduler.submit(
                TaskDescriptor(
                    task_id="task1",
                    payload={"slot": 1},
                    dependencies=[],
                ),
                worker_fn=_worker_fn,
                sync_fn=_shared_sync_should_not_run,
            )
            scheduler.submit(
                TaskDescriptor(
                    task_id="task2",
                    payload={"slot": 2},
                    dependencies=[],
                ),
                worker_fn=_worker_fn,
                sync_fn=_shared_sync_should_not_run,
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
            disable_parallel=False,
        )
        with wave_scheduler:
            wave_scheduler.submit(
                TaskDescriptor(
                    task_id="task1",
                    payload={"slot": 1},
                    dependencies=[],
                ),
                worker_fn=_worker_fn,
                sync_fn=_shared_sync_default,
            )
            wave_scheduler.submit(
                TaskDescriptor(
                    task_id="task2",
                    payload={"slot": 2},
                    dependencies=[],
                ),
                worker_fn=_worker_fn,
                sync_fn=_shared_sync_default,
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
            disable_parallel=True,
        )
        with wave_scheduler:
            wave_scheduler.submit(
                TaskDescriptor(
                    task_id="task1",
                    payload={"slot": 1},
                    dependencies=[],
                ),
                worker_fn=_worker_fn,
                sync_fn=_shared_sync_should_not_run,
            )
            wave_scheduler.submit(
                TaskDescriptor(
                    task_id="task2",
                    payload={"slot": 2},
                    dependencies=[],
                ),
                worker_fn=_worker_fn,
                sync_fn=_shared_sync_should_not_run,
            )
            _ = wave_scheduler.run()
        results["wave_disable"] = {
            "shared1": float(model.shared_mod1.p.detach().cpu().item()),
            "shared2": float(model.shared_mod2.p.detach().cpu().item()),
        }

        results_queue.put(results)
    finally:
        dist.destroy_process_group()


