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

import queue as py_queue
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import pygtrie
import torch
from torch import distributed as dist
from torch import nn

from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger

# DTS：进程池风格 submit/run；多卡 owner/队列与同步见 docs/zh/developer_guide/multi_card_quantization.md。

# 共享队列 ``queue.get`` 超时（秒），避免进程间异常时无限阻塞。
DISTRIBUTED_TASK_QUEUE_GET_TIMEOUT_S = 300

# 用户可见调度日志统一前缀（便于过滤）；性能指引常量勿改文案。
DTS_USER_LOG_PREFIX = "【DTS】 "

# 性能指引日志前缀（勿改文案；``test.cases.utils.distributed.test_dts_performance.TestDtsPerformanceGuidanceLogContract`` 依赖）。
DTS_PERF_LOG_RUN_TIME_SUMMARY_PREFIX = "DTS run time summary:"
DTS_PERF_LOG_NOT_SUITABLE_FOR_PARALLEL_PREFIX = "DTS not suitable for parallel"
DTS_PERF_LOG_SPEEDUP_RATIO_PREFIX = "DTS speedup ratio (T_run / sum(task_exec))"
DTS_PERF_LOG_SPEEDUP_SKIPPED_PREFIX = "DTS speedup ratio skipped"

# 由 runner 在 spawn 前创建后注入子进程，供 scheduler 共享任务抢占使用。
_DISTRIBUTED_TASK_WORK_QUEUE: Optional[Any] = None


def set_distributed_task_work_queue(q: Optional[Any]) -> None:
    """在分布式 worker 进程内注册共享任务队列（仅 ``mp.spawn`` 子进程路径，由 ``DPLayerWiseRunner`` 调用）。"""
    global _DISTRIBUTED_TASK_WORK_QUEUE
    _DISTRIBUTED_TASK_WORK_QUEUE = q


def get_distributed_task_work_queue() -> Optional[Any]:
    """返回当前进程已注入的共享队列；未注入时返回 ``None``（按 ``idx % world_size`` 静态指派 owner）。"""
    return _DISTRIBUTED_TASK_WORK_QUEUE


def clear_distributed_task_work_queue() -> None:
    """清理当前进程的共享队列引用（通常在 worker ``finally`` 中调用）。"""
    global _DISTRIBUTED_TASK_WORK_QUEUE
    _DISTRIBUTED_TASK_WORK_QUEUE = None


def _dp_tasks_executed_on_this_rank(n_tasks: int, rank: int, world_size: int, all_ranks_execute: bool) -> int:
    """DP 语义下本 rank 预计执行的任务个数（仅用于日志；队列抢跑时实际次数仍可能不同）。"""
    if all_ranks_execute:
        return n_tasks
    return sum(1 for i in range(n_tasks) if (i % world_size) == rank)


def _validate_dependency_paths(model: nn.Module, dependencies: Optional[List[str]]) -> None:
    """在 ``submit`` 阶段校验 ``dependencies`` 均可被 ``model.get_submodule`` 解析，避免拖到 ``run`` 同步阶段才失败。"""
    for raw in dependencies or []:
        if raw is None:
            raise SchemaValidateError(
                "DTS submit: dependency path must not be None",
                action=(
                    "Set dependencies to a list of valid module paths, e.g. "
                    "['model.layers.0.self_attn.q_proj']; use [] when no module is targeted."
                ),
            )
        path = str(raw).strip().strip(".")
        if not path:
            raise SchemaValidateError(
                "DTS submit: each dependency must be a non-empty module path (after strip).",
                action=(
                    "Remove empty items in dependencies and provide canonical submodule paths; "
                    "use dependencies=[] when no module is targeted."
                ),
            )
        try:
            model.get_submodule(path)
        except AttributeError as e:
            raise SchemaValidateError(
                f"DTS submit: invalid dependency path {raw!r} (resolved as {path!r}): not found under model.",
                action=(
                    "Check model.named_modules() to confirm full path names, and ensure the path "
                    "is valid on every rank when using distributed execution."
                ),
            ) from e


def _broadcast_tensor_process_group_safe(tensor: torch.Tensor, src: int) -> None:
    """对 ``tensor`` 执行 ``dist.broadcast``；HCCL/NCCL 进程组不支持 CPU 张量时，经本 rank 当前加速器设备做一次 staging。"""
    if not dist.is_initialized():
        return
    backend = str(dist.get_backend()).lower()
    if tensor.device.type != "cpu" or backend not in ("hccl", "nccl"):
        dist.broadcast(tensor, src=src)
        return
    rank = dist.get_rank()
    if backend == "hccl":
        dev = torch.device(f"npu:{torch.npu.current_device()}")
    else:
        dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    buf = tensor.detach().to(dev).contiguous()
    dist.broadcast(buf, src=src)
    if rank != src:
        tensor.copy_(buf.cpu())


@dataclass
class _TaskSpec:
    task_id: str
    dependencies: List[str] = field(default_factory=list)
    fn: Optional[Callable[..., Any]] = None
    args: Tuple[Any, ...] = ()
    kwargs: Dict[str, Any] = field(default_factory=dict)
    parallel: bool = True


@dataclass
class Task:
    spec: _TaskSpec
    sync_fn: Optional[Callable[["TaskExecutionRecord", "TaskSyncContext"], Any]] = None


@dataclass
class TaskExecutionRecord:
    """单任务执行摘要。"""
    task_id: str
    executor_rank: int
    result: Any = None
    dependencies: List[str] = field(default_factory=list)
    exception: Optional[str] = None
    exec_time_s: float = 0.0
    sync_time_s: float = 0.0
    sync_meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSyncContext:
    model: nn.Module
    rank: int
    world_size: int


class DTSMixin(ABC):
    """依赖模块自定义分布式同步：实现 ``distributed_sync``。"""

    @abstractmethod
    def distributed_sync(self, record: "TaskExecutionRecord", sync_ctx: TaskSyncContext) -> None:
        """各 rank 调用；集合通信顺序须一致。"""

    @staticmethod
    def default_state_sync(
            record: "TaskExecutionRecord",
            sync_ctx: TaskSyncContext,
            module: Optional[nn.Module],
    ) -> None:
        """调用 DTS 默认的模块参数/缓冲区同步实现。"""
        _default_module_state_sync(record, sync_ctx, module)

    @staticmethod
    def broadcast_tensor(tensor: torch.Tensor, src: int) -> None:
        """跨 rank broadcast 张量（对 CPU 张量做后端兼容处理）。"""
        _broadcast_tensor_process_group_safe(tensor, src)


def _default_module_state_sync(
        record: TaskExecutionRecord,
        sync_ctx: TaskSyncContext,
        module: Optional[nn.Module] = None,
) -> None:
    if module is None or not dist.is_initialized() or sync_ctx.world_size <= 1:
        return

    owner_rank = record.executor_rank

    def _infer_module_device(m: nn.Module) -> torch.device:
        for p in m.parameters(recurse=False):
            return p.device
        for b in m.buffers(recurse=False):
            return b.device
        return torch.device("cpu")

    def _sync_named_tensor(is_param: bool, name: str, tensor_like: Optional[torch.Tensor],
                           requires_grad: bool = False) -> None:
        meta = [None]
        if sync_ctx.rank == owner_rank:
            if tensor_like is None:
                raise RuntimeError(
                    f"Owner rank={owner_rank} missing {'parameter' if is_param else 'buffer'} {name!r} during default sync."
                )
            meta[0] = {
                "shape": tuple(tensor_like.shape),
                "dtype": tensor_like.dtype,
                "requires_grad": bool(requires_grad),
            }
        dist.broadcast_object_list(meta, src=owner_rank)
        owner_meta = meta[0]

        current = tensor_like
        if current is None or tuple(current.shape) != owner_meta["shape"] or current.dtype != owner_meta["dtype"]:
            new_tensor = torch.empty(owner_meta["shape"], dtype=owner_meta["dtype"],
                                     device=_infer_module_device(module))
            if is_param:
                new_param = nn.Parameter(new_tensor, requires_grad=owner_meta["requires_grad"])
                setattr(module, name, new_param)
                current = new_param
            else:
                module.register_buffer(name, new_tensor)
                current = module._buffers[name]
        _broadcast_tensor_process_group_safe(current.data if is_param else current, owner_rank)

    owner_param_names = [None]
    owner_buffer_names = [None]
    if sync_ctx.rank == owner_rank:
        owner_param_names[0] = [name for name, _ in module.named_parameters(recurse=False)]
        owner_buffer_names[0] = [name for name, _ in module.named_buffers(recurse=False)]
    dist.broadcast_object_list(owner_param_names, src=owner_rank)
    dist.broadcast_object_list(owner_buffer_names, src=owner_rank)

    for pname in owner_param_names[0] or []:
        p = module._parameters.get(pname)
        _sync_named_tensor(is_param=True, name=pname, tensor_like=p,
                           requires_grad=p.requires_grad if p is not None else False)
    for bname in owner_buffer_names[0] or []:
        b = module._buffers.get(bname)
        _sync_named_tensor(is_param=False, name=bname, tensor_like=b)


class _DtsSingleWaveSchedulerBase(ABC):
    """单波次调度基类（内部）；子类实现并行或本地全量语义。"""

    def __init__(self, model: nn.Module, task_id_prefix: str = "") -> None:
        self.model = model
        self._tasks: List[Task] = []
        self._task_id_prefix = str(task_id_prefix or "")
        self._next_task_seq: int = 0
        self._closed = False
        self._wave_dep_trie: pygtrie.StringTrie = pygtrie.StringTrie(separator=".")
        self._wave_parallel_key: Optional[bool] = None

    def __enter__(self) -> "_DtsSingleWaveSchedulerBase":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _ = (exc_type, exc, tb)
        self._closed = True

    @abstractmethod
    def submit(
            self,
            fn: Callable[..., Any],
            args: Tuple[Any, ...] = (),
            kwargs: Optional[Dict[str, Any]] = None,
            dependencies: Optional[List[str]] = None,
            sync_fn: Optional[Callable[["TaskExecutionRecord", "TaskSyncContext"], Any]] = None,
            parallel: bool = True,
            wave_parallel_key: Optional[bool] = None,
    ) -> None:
        """提交任务。"""

    @abstractmethod
    def run(self) -> List[TaskExecutionRecord]:
        """执行当前 wave。"""

    @abstractmethod
    def _has_conflict(self, parallel: bool) -> bool:
        """判断新任务是否与当前 wave 的并行语义冲突。"""

    def registered_dependency_paths(self) -> Set[str]:
        """本波次已登记的非空依赖路径集合（供分波调度器与测试观测）。"""
        return set(self._wave_dep_trie.keys())

    def _has_prefix_conflict_in_wave(self, dep: str) -> bool:
        """判断 ``dep`` 是否与本波次已登记路径冲突（同路径 / 前缀 / 子路径）。"""
        d = (dep or "").strip().strip(".")
        if not d:
            return False
        trie = self._wave_dep_trie
        if trie.has_key(d):
            return True
        if trie.has_subtrie(d):
            return True
        for _ in trie.prefixes(d):
            return True
        return False

    def dependencies_conflict_with_wave(self, deps: List[str]) -> bool:
        """候选 ``deps`` 是否与本波次已累积依赖冲突（含前缀冲突）；不校验路径是否在模型上存在。"""
        if not deps or len(self._wave_dep_trie) == 0:
            return False
        for d in deps:
            if self._has_prefix_conflict_in_wave(d):
                return True
        return False

    def submission_conflicts_with_wave(self, deps: List[str], wave_parallel_key: bool) -> bool:
        """依赖前缀冲突或 ``wave_parallel_key`` 与当前波次不一致则冲突。"""
        if self._wave_parallel_key is not None and wave_parallel_key != self._wave_parallel_key:
            return True
        return self.dependencies_conflict_with_wave(deps)

    def _register_wave_dependencies(self, deps: List[str]) -> None:
        for dep in deps:
            d = (dep or "").strip().strip(".")
            if d:
                self._wave_dep_trie[d] = True

    def _submit_common(
            self,
            fn: Callable[..., Any],
            args: Tuple[Any, ...] = (),
            kwargs: Optional[Dict[str, Any]] = None,
            dependencies: Optional[List[str]] = None,
            sync_fn: Optional[Callable[["TaskExecutionRecord", "TaskSyncContext"], Any]] = None,
            parallel: bool = True,
            wave_parallel_key: Optional[bool] = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("scheduler is closed")
        if self._has_conflict(parallel):
            expected = self._tasks[0].spec.parallel if self._tasks else parallel
            raise SchemaValidateError(
                "DTS submit: parallel must match other tasks in this wave "
                f"(expected {expected!r}, got {parallel!r}).",
                action=(
                    "Split tasks into separate waves by using consistent parallel flags per wave "
                    "or submit via DistributedTaskScheduler which auto-splits conflicting tasks."
                ),
            )
        deps = list(dependencies or [])
        _validate_dependency_paths(self.model, deps)
        if wave_parallel_key is not None:
            if not self._tasks:
                self._wave_parallel_key = wave_parallel_key
            elif self._wave_parallel_key != wave_parallel_key:
                raise SchemaValidateError(
                    "DTS wave submit: wave_parallel_key mismatch within the same wave "
                    f"(expected {self._wave_parallel_key!r}, got {wave_parallel_key!r}).",
                    action="Submit via DistributedTaskScheduler so tasks split across waves automatically.",
                )
        internal_id = f"{self._task_id_prefix}t{self._next_task_seq}"
        self._next_task_seq += 1
        spec = _TaskSpec(
            task_id=internal_id,
            dependencies=deps,
            fn=fn,
            args=tuple(args),
            kwargs=dict(kwargs or {}),
            parallel=parallel,
        )
        self._tasks.append(Task(spec=spec, sync_fn=sync_fn))
        self._register_wave_dependencies(deps)
        return None

    def _execute_local_task(self, task: Task, rank: int, world_size: int) -> Tuple[Any, float]:
        t0 = time.perf_counter()
        if task.spec.fn is None:
            raise RuntimeError(f"Task {task.spec.task_id} has no fn to execute.")
        out = task.spec.fn(*task.spec.args, **task.spec.kwargs)
        return out, (time.perf_counter() - t0)

    def _run_single_rank(self, rank: int, world_size: int) -> Tuple[Dict[str, Any], Dict[str, int], Dict[str, float]]:
        local_results: Dict[str, Any] = {}
        owner_map: Dict[str, int] = {}
        exec_time_map: Dict[str, float] = {}
        for task in self._tasks:
            spec = task.spec
            out, dur = self._execute_local_task(task, rank=rank, world_size=world_size)
            local_results[spec.task_id] = out
            exec_time_map[spec.task_id] = dur
            owner_map[spec.task_id] = rank
        return local_results, owner_map, exec_time_map

    def _execute_all_rank_tasks(
            self,
            task_indices: List[int],
            queue: Optional[Any],
            rank: int,
            world_size: int,
            local_results: Dict[str, Any],
            local_exec_rank: Dict[str, int],
            local_exec_time_s: Dict[str, float],
            all_ranks_execute_tasks: bool = False,
    ) -> None:
        if not task_indices:
            return
        if all_ranks_execute_tasks:
            for i in task_indices:
                task = self._tasks[i]
                spec = task.spec
                out, dur = self._execute_local_task(task, rank, world_size)
                local_results[spec.task_id] = out
                local_exec_time_s[spec.task_id] = dur
                local_exec_rank[spec.task_id] = 0
            return
        if queue is not None:
            if rank == 0:
                for i in task_indices:
                    queue.put(i)
                for _ in range(world_size):
                    queue.put(None)
            while True:
                try:
                    idx = queue.get(timeout=DISTRIBUTED_TASK_QUEUE_GET_TIMEOUT_S)
                except py_queue.Empty as e:
                    raise RuntimeError(
                        f"DistributedTaskScheduler queue.get() timeout after {DISTRIBUTED_TASK_QUEUE_GET_TIMEOUT_S}s. "
                        "Possible shared queue visibility issue or upstream producer stall."
                    ) from e
                if idx is None:
                    break
                task = self._tasks[idx]
                out, dur = self._execute_local_task(task, rank, world_size)
                spec = task.spec
                local_results[spec.task_id] = out
                local_exec_time_s[spec.task_id] = dur
                local_exec_rank[spec.task_id] = rank
        else:
            for i in task_indices:
                task = self._tasks[i]
                owner = i % world_size
                if rank == owner:
                    out, dur = self._execute_local_task(task, rank, world_size)
                    spec = task.spec
                    local_results[spec.task_id] = out
                    local_exec_time_s[spec.task_id] = dur
                    local_exec_rank[spec.task_id] = owner

    def _merge_owner_map_multirank(self, local_exec_rank: Dict[str, int], world_size: int) -> Dict[str, int]:
        gathered_exec: List[Optional[Dict[str, int]]] = [None] * world_size
        dist.all_gather_object(gathered_exec, local_exec_rank)
        owner_map: Dict[str, int] = {}
        for d in gathered_exec:
            if d:
                owner_map.update(d)
        return owner_map

    def _merge_exec_time_map_multirank(self, local_exec_time_s: Dict[str, float], world_size: int) -> Dict[str, float]:
        gathered: List[Optional[Dict[str, float]]] = [None] * world_size
        dist.all_gather_object(gathered, local_exec_time_s)
        merged: Dict[str, float] = {}
        for d in gathered:
            if d:
                merged.update(d)
        return merged

    def _sync_all_task(
        self,
        owner_map: Dict[str, int],
        local_results: Dict[str, Any],
        exec_time_map: Dict[str, float],
        rank: int,
        world_size: int,
        sync_enabled: bool = True,
    ) -> List[TaskExecutionRecord]:
        sync_ctx = TaskSyncContext(
            model=self.model,
            rank=rank,
            world_size=world_size,
        )
        records: List[TaskExecutionRecord] = []
        for task in self._tasks:
            spec = task.spec
            if spec.task_id not in owner_map:
                raise RuntimeError(f"Task {spec.task_id} has no executor record after run.")
            record = TaskExecutionRecord(
                task_id=spec.task_id,
                executor_rank=owner_map[spec.task_id],
                result=local_results.get(spec.task_id),
                dependencies=list(spec.dependencies or []),
                exec_time_s=float(exec_time_map.get(spec.task_id, 0.0) or 0.0),
            )
            if not sync_enabled:
                records.append(record)
                continue
            t0 = time.perf_counter()
            self._sync_task(task, record, sync_ctx)
            record.sync_time_s = time.perf_counter() - t0
            records.append(record)
        return records

    def _sync_task(self, task: Task, record: TaskExecutionRecord, sync_ctx: TaskSyncContext) -> None:
        if task.sync_fn is not None:
            task.sync_fn(record, sync_ctx)
            return

        modules: List[Optional[nn.Module]] = []
        if task.spec.dependencies:
            for dep in task.spec.dependencies:
                module = self.model.get_submodule(dep)
                modules.append(module)
        else:
            modules = [None]

        for module in modules:
            if module is None:
                _default_module_state_sync(record, sync_ctx, None)
                continue
            if isinstance(module, DTSMixin):
                module.distributed_sync(record, sync_ctx)
                continue
            # 依赖路径可能指向父模块：在子模块树内逐节点同步。
            # ``module.modules()`` 包含自身；当存在子模块时，仅同步子树节点，避免父节点重复同步。
            submodules = [sub for sub in module.modules() if sub is not module]
            if not submodules:
                submodules = [module]
            for sub in submodules:
                if isinstance(sub, DTSMixin):
                    sub.distributed_sync(record, sync_ctx)
                else:
                    _default_module_state_sync(record, sync_ctx, sub)

    def _build_records_without_sync(
        self,
        owner_map: Dict[str, int],
        local_results: Dict[str, Any],
        exec_time_map: Dict[str, float],
    ) -> List[TaskExecutionRecord]:
        records: List[TaskExecutionRecord] = []
        for task in self._tasks:
            spec = task.spec
            if spec.task_id not in owner_map:
                raise RuntimeError(f"Task {spec.task_id} has no executor record after run.")
            records.append(
                TaskExecutionRecord(
                    task_id=spec.task_id,
                    executor_rank=owner_map[spec.task_id],
                    result=local_results.get(spec.task_id),
                    dependencies=list(spec.dependencies or []),
                    exec_time_s=float(exec_time_map.get(spec.task_id, 0.0) or 0.0),
                )
            )
        return records

    def _finalize_local_wave_no_sync(
            self,
            owner_map: Dict[str, int],
            local_results: Dict[str, Any],
            exec_time_map: Dict[str, float],
            rank: int,
            world_size: int,
            t_run_wall_start: float,
    ) -> List[TaskExecutionRecord]:
        _log = get_logger()
        _log.info(
            DTS_USER_LOG_PREFIX + "run stage(sync): synchronize task results skip_sync_count=%s",
            len(self._tasks),
        )
        records = self._build_records_without_sync(owner_map, local_results, exec_time_map)
        total_exec_s = sum(float(r.exec_time_s or 0.0) for r in records)
        total_sync_s = sum(float(r.sync_time_s or 0.0) for r in records)
        ratio = (total_exec_s / total_sync_s) if total_sync_s > 0 else float("inf")
        _log.debug(
            DTS_USER_LOG_PREFIX
            + DTS_PERF_LOG_RUN_TIME_SUMMARY_PREFIX
            + " rank=%s world_size=%s total_exec_s=%.6f total_sync_s=%.6f exec_over_sync=%.6f",
            rank,
            world_size,
            total_exec_s,
            total_sync_s,
            ratio,
        )
        if total_sync_s > 0 and ratio <= 1.0:
            _log.debug(
                DTS_USER_LOG_PREFIX
                + DTS_PERF_LOG_NOT_SUITABLE_FOR_PARALLEL_PREFIX
                + ": exec_over_sync=%.6f (<=1). Sync cost dominates.",
                ratio,
            )
        _ = t_run_wall_start
        _log.info(
            DTS_USER_LOG_PREFIX + "DistributedTaskScheduler.run done: rank=%s record_count=%s",
            rank,
            len(records),
        )
        return records


class _DtsMultiRankParallelWaveScheduler(_DtsSingleWaveSchedulerBase):
    def __init__(self, model: nn.Module, task_id_prefix: str = "") -> None:
        super().__init__(model, task_id_prefix)
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if world_size <= 1:
            raise SchemaValidateError(
                "DTS parallel wave requires multi-rank environment (world_size > 1).",
                action="Use _DtsSequentialWaveScheduler for single-rank or no-parallel semantics.",
            )

    def _has_conflict(self, parallel: bool) -> bool:
        if not self._tasks:
            return parallel is not True
        return self._tasks[0].spec.parallel != parallel

    def submit(
            self,
            fn: Callable[..., Any],
            args: Tuple[Any, ...] = (),
            kwargs: Optional[Dict[str, Any]] = None,
            dependencies: Optional[List[str]] = None,
            sync_fn: Optional[Callable[["TaskExecutionRecord", "TaskSyncContext"], Any]] = None,
            parallel: bool = True,
            wave_parallel_key: Optional[bool] = None,
    ) -> None:
        return self._submit_common(
            fn,
            args=args,
            kwargs=kwargs,
            dependencies=dependencies,
            sync_fn=sync_fn,
            parallel=parallel,
            wave_parallel_key=wave_parallel_key,
        )

    def run(self) -> List[TaskExecutionRecord]:
        if not self._tasks:
            return []

        t_run_wall_start = time.perf_counter()
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        _log = get_logger()
        _log.info(
            DTS_USER_LOG_PREFIX + "DistributedTaskScheduler.run start: rank=%s world_size=%s task_count=%s",
            rank,
            world_size,
            len(self._tasks),
        )

        gathered_counts: List[Optional[int]] = [None] * world_size
        dist.all_gather_object(gathered_counts, int(len(self._tasks)))
        if len(set(gathered_counts)) != 1:
            raise RuntimeError(
                "DTS submit mismatch across ranks when disable_parallel=False. "
                f"rank={rank} gathered_task_counts={gathered_counts}"
            )

        n_tasks = len(self._tasks)
        task_indices = list(range(n_tasks))
        local_results = {}
        local_exec_rank: Dict[str, int] = {}
        local_exec_time_s: Dict[str, float] = {}
        queue = get_distributed_task_work_queue()
        _log.info(
            DTS_USER_LOG_PREFIX + "DTS owner policy: queue=%s (None -> i%%ws owner; set via set_distributed_task_work_queue)",
            "shared" if queue is not None else "static_rr",
        )
        executed_here = _dp_tasks_executed_on_this_rank(n_tasks, rank, world_size, False)
        _log.info(
            DTS_USER_LOG_PREFIX + "run stage(multi-rank): task_count=%s executed_on_this_rank(estimate)=%s queue=%s disable_parallel=%s",
            n_tasks,
            executed_here,
            queue is not None,
            False,
        )
        self._execute_all_rank_tasks(
            task_indices,
            queue,
            rank,
            world_size,
            local_results,
            local_exec_rank,
            local_exec_time_s,
            all_ranks_execute_tasks=False,
        )
        owner_map = self._merge_owner_map_multirank(local_exec_rank, world_size)
        exec_time_map = self._merge_exec_time_map_multirank(local_exec_time_s, world_size)

        _log.info(
            DTS_USER_LOG_PREFIX + "run stage(sync): synchronize task results skip_sync_count=%s",
            0,
        )
        records = self._sync_all_task(
            owner_map,
            local_results,
            exec_time_map,
            rank,
            world_size,
            sync_enabled=True,
        )
        total_exec_s = sum(float(r.exec_time_s or 0.0) for r in records)
        total_sync_s = sum(float(r.sync_time_s or 0.0) for r in records)
        ratio = (total_exec_s / total_sync_s) if total_sync_s > 0 else float("inf")
        _log.debug(
            DTS_USER_LOG_PREFIX
            + DTS_PERF_LOG_RUN_TIME_SUMMARY_PREFIX
            + " rank=%s world_size=%s total_exec_s=%.6f total_sync_s=%.6f exec_over_sync=%.6f",
            rank,
            world_size,
            total_exec_s,
            total_sync_s,
            ratio,
        )
        if total_sync_s > 0 and ratio <= 1.0:
            _log.debug(
                DTS_USER_LOG_PREFIX
                + DTS_PERF_LOG_NOT_SUITABLE_FOR_PARALLEL_PREFIX
                + ": exec_over_sync=%.6f (<=1). Sync cost dominates.",
                ratio,
            )
        if world_size > 1:
            t_run_wall_s = time.perf_counter() - t_run_wall_start
            if total_exec_s > 0:
                speedup_ratio = t_run_wall_s / float(total_exec_s)
                _log.info(
                    DTS_USER_LOG_PREFIX
                    + DTS_PERF_LOG_SPEEDUP_RATIO_PREFIX
                    + ": rank=%s world_size=%s T_run_s=%.6f sum_task_exec_s=%.6f ratio=%.6f",
                    rank,
                    world_size,
                    t_run_wall_s,
                    total_exec_s,
                    speedup_ratio,
                )
            else:
                _log.info(
                    DTS_USER_LOG_PREFIX
                    + DTS_PERF_LOG_SPEEDUP_SKIPPED_PREFIX
                    + ": rank=%s sum_task_exec_s=0 (no measurable task exec time)",
                    rank,
                )
        _log.info(
            DTS_USER_LOG_PREFIX + "DistributedTaskScheduler.run done: rank=%s record_count=%s",
            rank,
            len(records),
        )
        return records


class _DtsSequentialWaveScheduler(_DtsSingleWaveSchedulerBase):
    def _has_conflict(self, parallel: bool) -> bool:
        _ = parallel
        return False

    def submit(
            self,
            fn: Callable[..., Any],
            args: Tuple[Any, ...] = (),
            kwargs: Optional[Dict[str, Any]] = None,
            dependencies: Optional[List[str]] = None,
            sync_fn: Optional[Callable[["TaskExecutionRecord", "TaskSyncContext"], Any]] = None,
            parallel: bool = True,
            wave_parallel_key: Optional[bool] = None,
    ) -> None:
        _ = parallel
        return self._submit_common(
            fn,
            args=args,
            kwargs=kwargs,
            dependencies=dependencies,
            sync_fn=sync_fn,
            parallel=False,
            wave_parallel_key=wave_parallel_key,
        )

    def run(self) -> List[TaskExecutionRecord]:
        if not self._tasks:
            return []

        t_run_wall_start = time.perf_counter()
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        _log = get_logger()
        _log.info(
            DTS_USER_LOG_PREFIX + "DistributedTaskScheduler.run start: rank=%s world_size=%s task_count=%s",
            rank,
            world_size,
            len(self._tasks),
        )

        if world_size == 1:
            _log.info(DTS_USER_LOG_PREFIX + "run stage(single-rank): execute local tasks")
            local_results, owner_map, exec_time_map = self._run_single_rank(0, 1)
        else:
            _log.info(
                DTS_USER_LOG_PREFIX + "run stage(no-parallel wave): each rank executes all %s tasks locally; cross-rank sync skipped",
                len(self._tasks),
            )
            n_tasks = len(self._tasks)
            task_indices = list(range(n_tasks))
            local_results: Dict[str, Any] = {}
            local_exec_rank: Dict[str, int] = {}
            local_exec_time_s: Dict[str, float] = {}
            self._execute_all_rank_tasks(
                task_indices,
                None,
                rank,
                world_size,
                local_results,
                local_exec_rank,
                local_exec_time_s,
                all_ranks_execute_tasks=True,
            )
            owner_map = self._merge_owner_map_multirank(local_exec_rank, world_size)
            exec_time_map = self._merge_exec_time_map_multirank(local_exec_time_s, world_size)

        return self._finalize_local_wave_no_sync(
            owner_map,
            local_results,
            exec_time_map,
            rank,
            world_size,
            t_run_wall_start,
        )


class DistributedTaskScheduler:
    """分波调度：依赖/前缀与 parallel 语义冲突则新开波次；详见 multi_card_quantization 文档。"""

    _global_disable_parallel: bool = False

    @classmethod
    def set_global_disable_parallel(cls, val: bool) -> None:
        """设置全局 disable_parallel 标志，由模型适配器按需调用。"""
        cls._global_disable_parallel = val

    @classmethod
    def get_global_disable_parallel(cls) -> bool:
        """获取全局 disable_parallel 标志。"""
        return cls._global_disable_parallel

    def __init__(
            self,
            model: nn.Module,
            disable_parallel: bool = False,
    ) -> None:
        self.model = model
        self.disable_parallel = disable_parallel
        self._waves: List[_DtsSingleWaveSchedulerBase] = []
        self._closed = False

    def __enter__(self) -> "DistributedTaskScheduler":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _ = (exc_type, exc, tb)
        self._closed = True

    def _must_start_new_wave(self, deps: List[str], wave_parallel_key: bool) -> bool:
        """若需新建波次：无波次，或与当前最后一波在依赖/并行类别上冲突。"""
        if not self._waves:
            return True
        return self._waves[-1].submission_conflicts_with_wave(deps, wave_parallel_key)

    def submit(
            self,
            fn: Callable[..., Any],
            args: Tuple[Any, ...] = (),
            kwargs: Optional[Dict[str, Any]] = None,
            dependencies: Optional[List[str]] = None,
            sync_fn: Optional[Callable[["TaskExecutionRecord", "TaskSyncContext"], Any]] = None,
            parallel: bool = True,
    ) -> None:
        if self._closed:
            raise RuntimeError("DistributedTaskScheduler is closed")

        deps = list(dependencies or [])
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        single_rank = world_size <= 1
        effective_local_only = single_rank or self.disable_parallel or self._global_disable_parallel or (not parallel)
        wave_parallel_key = bool(parallel)
        inner_parallel = not effective_local_only
        if self._must_start_new_wave(deps, wave_parallel_key):
            wave_idx = len(self._waves)
            if effective_local_only:
                new_wave = _DtsSequentialWaveScheduler(self.model, task_id_prefix=f"w{wave_idx}_")
            else:
                new_wave = _DtsMultiRankParallelWaveScheduler(self.model, task_id_prefix=f"w{wave_idx}_")
            new_wave.submit(
                fn,
                args=args,
                kwargs=kwargs,
                dependencies=deps,
                sync_fn=sync_fn,
                parallel=inner_parallel,
                wave_parallel_key=wave_parallel_key,
            )
            self._waves.append(new_wave)
        else:
            _ = self._waves[-1].submit(
                fn,
                args=args,
                kwargs=kwargs,
                dependencies=deps,
                sync_fn=sync_fn,
                parallel=inner_parallel,
                wave_parallel_key=wave_parallel_key,
            )
        return None

    def run(self) -> List[TaskExecutionRecord]:
        if not self._waves:
            return []

        all_records: List[TaskExecutionRecord] = []
        for wave in self._waves:
            with wave:
                all_records.extend(wave.run())

        return all_records
