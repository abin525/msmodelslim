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

from dataclasses import dataclass, field
import queue as py_queue
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple

import pygtrie
import torch
from torch import distributed as dist
from torch import nn

from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import logger_setter, get_logger

# ---------------------------------------------------------------------------
# 分布式任务并行调度器（DistributedTaskScheduler）
# ---------------------------------------------------------------------------
#
# 用途
#   在多卡 ``torch.distributed`` 环境下，将「任务提交 → 执行 → 同步」拆成可复用流程：
#   - 对外采用接近进程池的提交接口：``submit(fn, args=(), kwargs=None, dependencies=..., sync_fn=..., parallel=True)``；
#   - 调度器内部生成 ``task_id``，并用 ``submit_index`` 记录提交顺序；
#   - 执行阶段直接调用 ``fn(*args, **kwargs)``（参数由 ``args/kwargs`` 显式提供；如需 model/rank/world_size 等上下文，建议通过闭包或 partial 捕获）；
#   - 单卡与多卡共用同一套 ``with / submit / run`` 调用方式，便于算法侧平滑升级。
#
# 基本用法（单卡或多卡代码一致）
#
#   from functools import partial
#
#   scheduler = DistributedTaskScheduler(model=model)
#   with scheduler:
#       fn = partial(my_fn, model)  # 或用闭包捕获上下文
#       scheduler.submit(fn, arg1, arg2, dependencies=["m1"], sync_fn=my_sync)  # sync_fn optional
#       records = scheduler.run()
#
#   ``run()`` 返回 ``List[TaskExecutionRecord]``，并按 ``submit_index`` 升序稳定排序。
#   调用方可用 ``submit_index`` 将 records 与提交顺序一一对齐。
#
# 多卡执行（DP-only）
#   - 本波次内任务均为同一类「可多 rank 分摊」工作项：默认由单一 owner rank 执行具体任务函数
#     （注入共享队列时各 rank 抢跑；无队列时按任务下标 ``idx % world_size`` 指派 owner），
#     同步阶段再按提交顺序在各 rank 对齐。
#   - ``disable_parallel=True`` 时：每个 rank 本地执行全部任务，并跳过跨 rank 同步对齐（由调用方保证语义）。
#   - 三级并行控制：全局 ``set_global_disable_parallel``、调度器 ``disable_parallel``、任务 ``submit(..., parallel=...)``
#     组合决定波次实现类与是否走 owner/同步。
#
# 共享队列（多进程 spawn 场景）
#   父进程在 ``mp.spawn`` 前创建 ``multiprocessing.Queue``，经 ``DPLayerWiseRunner`` 在子进程内调用
#   ``set_distributed_task_work_queue(queue)`` 注入；各 rank 从队列取任务下标，rank0 入队下标与 ``None`` 哨兵。
#   未注入队列时按 ``idx % world_size`` 静态指派 owner（``idx`` 为任务在 ``_tasks`` 中的下标）。
#
# 同步阶段
#   - 若 ``sync_fn`` 非空：由其在各 rank 上按任务顺序调用（需自行保证集合通信顺序一致）。
#   - 否则：按 ``dependencies`` 定位模块；若模块混入 ``DTSMixin`` 则调用其 ``distributed_sync``；
#     否则回退到默认同步函数（本文件提供的 ``_default_module_state_sync``）。
#
# ---------------------------------------------------------------------------

# 共享队列 ``queue.get`` 超时（秒），避免进程间异常时无限阻塞。
DISTRIBUTED_TASK_QUEUE_GET_TIMEOUT_S = 300

# ---------------------------------------------------------------------------
# 多卡并行 wave 末尾「性能指引」日志的稳定前缀（便于运维 grep / 文档引用）。
#
# ``test_dts_performance.TestDtsPerformanceGuidanceLogContract`` 依赖这些前缀与对应
# ``_log.debug`` / ``_log.info`` 调用存在；请勿随意删除或弱化，以免开发者失去
# 「何种 workload 适合 DTS」的运行时提示。
# ---------------------------------------------------------------------------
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
    """DTS 内部任务规格：包含调度与同步所需的最小信息。"""

    submit_index: int
    task_id: str
    dependencies: List[str] = field(default_factory=list)
    fn: Optional[Callable[..., Any]] = None
    args: Tuple[Any, ...] = ()
    kwargs: Dict[str, Any] = field(default_factory=dict)
    # 任务级：是否参与跨 rank 并行（owner/队列）语义；与全局/调度器级组合见文档「三级并行控制」。
    parallel: bool = True


@dataclass
class Task:
    """DTS 内部管理的任务对象：描述符 + 执行函数 + 同步函数（均为本地对象，不跨进程传递）。"""

    spec: _TaskSpec
    sync_fn: Optional[Callable[["TaskExecutionRecord", "TaskSyncContext"], Any]] = None


@dataclass
class TaskExecutionRecord:
    """单次 ``run()`` 内每个任务在各 rank 侧可见的执行结果摘要（外部消费主入口）。

    字段说明（按外部使用优先级）：

    - ``submit_index``：
      DTS 内部生成的全局提交序号。``DistributedTaskScheduler.run()`` 返回列表会按该字段升序稳定排序；
      业务侧应优先使用它将 records 与提交顺序一一对齐。
    - ``task_id``：
      DTS 内部调试标识（如 ``w0_t3``）。用于日志排障和同一次 ``run`` 内快速定位，不建议作为持久业务主键。
    - ``executor_rank``：
      该任务实际执行 ``fn`` 的 rank（owner）。在 ``parallel=False`` 的本地波次下通常为 ``0``（约定值）；
      在并行波次下为真实 owner rank（队列抢占或 ``idx % world_size`` 指派）。
    - ``result``：
      执行函数 ``fn(*args, **kwargs)`` 的返回值。仅执行该任务的 owner rank 会产生本地值，其他 rank 侧通常为 ``None``；
      若业务需要全 rank 可见结果，请在 ``sync_fn`` 中自行广播/聚合并写回可共享状态。
    - ``dependencies``：
      任务提交时的依赖路径快照（字符串列表），用于回溯该任务影响的模块范围与分波决策依据。
    - ``exception``：
      预留字段。当前 DTS 主路径在异常时直接抛出，不依赖该字段承载错误；保留用于后续扩展“错误收集而不中断”模式。
    - ``exec_time_s``：
      任务执行耗时（秒）。由 owner rank 统计，并在多 rank 下通过 gather 合并后写入各 rank 记录，便于统一观测。
    - ``sync_time_s``：
      本 rank 上该任务同步阶段耗时（秒）。若该任务跳过同步（例如本地波次 ``parallel=False``）则为 ``0``。
    - ``sync_meta``：
      同步阶段附加元信息字典，供自定义 ``sync_fn`` 或未来扩展填充诊断数据（默认空字典）。
    """

    submit_index: int
    task_id: str
    executor_rank: int
    result: Any = None
    dependencies: List[str] = field(default_factory=list)
    exception: Optional[str] = None
    # 任务真实执行耗时（由 executor rank 统计并在 multi-rank 下合并广播）
    exec_time_s: float = 0.0
    # 本 rank 上该任务同步耗时（跳过同步则为 0）
    sync_time_s: float = 0.0
    sync_meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSyncContext:
    """同步阶段传入 ``sync_fn`` / 模块同步函数的上下文。"""

    model: nn.Module
    rank: int
    world_size: int


class DTSMixin(ABC):
    """可选的模块同步协议。

    若某个依赖模块需要自定义分布式同步逻辑，可混入该抽象类并实现 ``distributed_sync``。
    DTS 在同步阶段会对 ``dependencies`` 中解析到的模块按优先级调用该方法。
    """

    @abstractmethod
    def distributed_sync(self, record: "TaskExecutionRecord", sync_ctx: TaskSyncContext) -> None:
        """在所有 rank 上执行的同步逻辑（需保证集合通信顺序一致）。"""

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
    """默认模块状态同步：按 owner rank 同步当前模块的直接参数与缓冲区（recurse=False）。"""
    if module is None or not dist.is_initialized() or sync_ctx.world_size <= 1:
        return

    owner_rank = record.executor_rank

    def _infer_module_device(m: nn.Module) -> torch.device:
        for p in m.parameters(recurse=False):
            return p.device
        for b in m.buffers(recurse=False):
            return b.device
        return torch.device("cpu")

    def _sync_named_tensor(is_param: bool, name: str, tensor_like: Optional[torch.Tensor], requires_grad: bool = False) -> None:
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
            new_tensor = torch.empty(owner_meta["shape"], dtype=owner_meta["dtype"], device=_infer_module_device(module))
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
        _sync_named_tensor(is_param=True, name=pname, tensor_like=p, requires_grad=p.requires_grad if p is not None else False)
    for bname in owner_buffer_names[0] or []:
        b = module._buffers.get(bname)
        _sync_named_tensor(is_param=False, name=bname, tensor_like=b)


@logger_setter("msmodelslim.core.runner.distributed_task_scheduler")
class _DtsSingleWaveSchedulerBase(ABC):
    """单波次 DTS 调度基类（**内部使用**）。

    子类区分「跨 rank 并行波次」与「各 rank 本地全量执行波次」。
    基类只提供公共工具函数；语义分支由子类显式实现 ``submit``/``run``。
    """

    def __init__(self, model: nn.Module, task_id_prefix: str = "") -> None:
        self.model = model
        self._tasks: List[Task] = []
        self._task_id_prefix = str(task_id_prefix or "")
        self._next_task_seq: int = 0
        self._next_submit_index: int = 0
        self._closed = False
        # 本波次已提交任务的 ``dependencies`` 前缀索引（用于与 ``DistributedTaskScheduler`` 分波决策对齐）。
        self._wave_dep_trie: pygtrie.StringTrie = pygtrie.StringTrie(separator=".")
        # 与 ``DistributedTaskScheduler.submit(..., parallel=...)`` 对齐的波次并行类别（首任务入队时写入）。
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

    def registered_dependency_paths(self) -> set[str]:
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
        """拟提交任务是否与当前波次冲突：依赖（含前缀）或并行类别（``wave_parallel_key``）不一致。

        ``wave_parallel_key`` 与 ``DistributedTaskScheduler`` 中 ``bool(submit(..., parallel=...))`` 一致，
        与单波次内 ``TaskSpec.parallel``（经 ``effective_local_only`` 归一化后的执行语义）区分。
        """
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
        submit_index = int(self._next_submit_index)
        self._next_submit_index += 1
        spec = _TaskSpec(
            submit_index=submit_index,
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
        _log = get_logger()
        local_results: Dict[str, Any] = {}
        owner_map: Dict[str, int] = {}
        exec_time_map: Dict[str, float] = {}
        for task in self._tasks:
            spec = task.spec
            _log.debug("run single-rank execute: task_id=%s", spec.task_id)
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
        _log = get_logger()
        _log.debug(
            "run multi-rank execution: rank=%s queue=%s task_count=%s",
            rank,
            queue is not None,
            len(task_indices),
        )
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
        skip_sync_task_ids: Optional[set[str]] = None,
    ) -> List[TaskExecutionRecord]:
        _log = get_logger()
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
                submit_index=int(spec.submit_index),
                task_id=spec.task_id,
                executor_rank=owner_map[spec.task_id],
                result=local_results.get(spec.task_id),
                dependencies=list(spec.dependencies or []),
                exec_time_s=float(exec_time_map.get(spec.task_id, 0.0) or 0.0),
            )
            if skip_sync_task_ids is not None and spec.task_id in skip_sync_task_ids:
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
            if module is not None and isinstance(module, DTSMixin):
                module.distributed_sync(record, sync_ctx)
                continue
            _default_module_state_sync(record, sync_ctx, module)


class _DtsMultiRankParallelWaveScheduler(_DtsSingleWaveSchedulerBase):
    """多 rank 并行语义的单波次调度（owner/队列）。"""

    def __init__(self, model: nn.Module, task_id_prefix: str = "") -> None:
        super().__init__(model, task_id_prefix)
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if world_size <= 1:
            raise SchemaValidateError(
                "DTS parallel wave requires multi-rank environment (world_size > 1).",
                action="Use _DtsSequtentialWaveScheduler for single-rank/local execution.",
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
        self._submit_common(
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
            "DistributedTaskScheduler.run start: rank=%s world_size=%s task_count=%s",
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
        if queue is not None:
            _log.info(
                "DTS owner policy: shared work queue injected -> ranks steal task indices via "
                "queue.get (dynamic owner per task); rank0 enqueues indices and None sentinels."
            )
        else:
            _log.info(
                "DTS owner policy: no shared work queue -> static round-robin within this wave: "
                "task at local index i is assigned to owner rank (i %% world_size). "
                "Inject set_distributed_task_work_queue(q) (e.g. from DPLayerWiseRunner) for steal scheduling."
            )
        executed_here = _dp_tasks_executed_on_this_rank(n_tasks, rank, world_size, False)
        _log.info(
            "run stage(multi-rank): task_count=%s executed_on_this_rank(estimate)=%s queue=%s disable_parallel=%s",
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

        skip_sync_task_ids: set[str] = set()
        _log.info(
            "run stage(sync): synchronize task results skip_sync_count=%s",
            0,
        )
        records = self._sync_all_task(
            owner_map,
            local_results,
            exec_time_map,
            rank,
            world_size,
            skip_sync_task_ids=skip_sync_task_ids,
        )
        total_exec_s = sum(float(r.exec_time_s or 0.0) for r in records)
        total_sync_s = sum(float(r.sync_time_s or 0.0) for r in records)
        ratio = (total_exec_s / total_sync_s) if total_sync_s > 0 else float("inf")
        _log.debug(
            DTS_PERF_LOG_RUN_TIME_SUMMARY_PREFIX
            + " rank=%s world_size=%s total_exec_s=%.6f total_sync_s=%.6f exec_over_sync=%.6f",
            rank,
            world_size,
            total_exec_s,
            total_sync_s,
            ratio,
        )
        if total_sync_s > 0 and ratio <= 1.0:
            _log.debug(
                DTS_PERF_LOG_NOT_SUITABLE_FOR_PARALLEL_PREFIX
                + ": exec_over_sync=%.6f (<=1). Sync cost dominates.",
                ratio,
            )
        if world_size > 1:
            t_run_wall_s = time.perf_counter() - t_run_wall_start
            if total_exec_s > 0:
                speedup_ratio = t_run_wall_s / float(total_exec_s)
                _log.info(
                    DTS_PERF_LOG_SPEEDUP_RATIO_PREFIX
                    + ": rank=%s world_size=%s T_run_s=%.6f sum_task_exec_s=%.6f ratio=%.6f",
                    rank,
                    world_size,
                    t_run_wall_s,
                    total_exec_s,
                    speedup_ratio,
                )
            else:
                _log.info(
                    DTS_PERF_LOG_SPEEDUP_SKIPPED_PREFIX
                    + ": rank=%s sum_task_exec_s=0 (no measurable task exec time)",
                    rank,
                )
        _log.info("DistributedTaskScheduler.run done: rank=%s record_count=%s", rank, len(records))
        return records


class _DtsSequtentialWaveScheduler(_DtsSingleWaveSchedulerBase):
    """串行语义波次：各 rank 本地执行全部任务并跳过跨 rank 同步对齐。"""

    def _has_conflict(self, parallel: bool) -> bool:
        # 本地 wave 始终规范化为 parallel=False，不与调用侧默认值耦合。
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
        self._submit_common(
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
            "DistributedTaskScheduler.run start: rank=%s world_size=%s task_count=%s",
            rank,
            world_size,
            len(self._tasks),
        )

        if world_size == 1:
            _log.info("run stage(single-rank): execute local tasks")
            local_results, owner_map, exec_time_map = self._run_single_rank(0, 1)
        else:
            n_tasks = len(self._tasks)
            task_indices = list(range(n_tasks))
            local_results = {}
            local_exec_rank: Dict[str, int] = {}
            local_exec_time_s: Dict[str, float] = {}
            queue = get_distributed_task_work_queue()
            if queue is not None:
                _log.info(
                    "DTS owner policy: shared work queue injected -> ranks steal task indices via "
                    "queue.get (dynamic owner per task); rank0 enqueues indices and None sentinels."
                )
            else:
                _log.info(
                    "DTS owner policy: no shared work queue -> static round-robin within this wave: "
                    "task at local index i is assigned to owner rank (i %% world_size). "
                    "Inject set_distributed_task_work_queue(q) (e.g. from DPLayerWiseRunner) for steal scheduling."
                )
            executed_here = _dp_tasks_executed_on_this_rank(n_tasks, rank, world_size, True)
            _log.info(
                "run stage(multi-rank): task_count=%s executed_on_this_rank(estimate)=%s queue=%s disable_parallel=%s",
                n_tasks,
                executed_here,
                queue is not None,
                True,
            )
            self._execute_all_rank_tasks(
                task_indices,
                queue,
                rank,
                world_size,
                local_results,
                local_exec_rank,
                local_exec_time_s,
                all_ranks_execute_tasks=True,
            )
            owner_map = self._merge_owner_map_multirank(local_exec_rank, world_size)
            exec_time_map = self._merge_exec_time_map_multirank(local_exec_time_s, world_size)

        # 串行波次语义：不执行同步钩子（含单卡），仅返回执行记录。
        skip_sync_task_ids: set[str] = {t.spec.task_id for t in self._tasks}
        _log.info(
            "run stage(sync): synchronize task results skip_sync_count=%s",
            len(skip_sync_task_ids),
        )
        records = self._sync_all_task(
            owner_map,
            local_results,
            exec_time_map,
            rank,
            world_size,
            skip_sync_task_ids=skip_sync_task_ids,
        )
        total_exec_s = sum(float(r.exec_time_s or 0.0) for r in records)
        total_sync_s = sum(float(r.sync_time_s or 0.0) for r in records)
        ratio = (total_exec_s / total_sync_s) if total_sync_s > 0 else float("inf")
        _log.debug(
            DTS_PERF_LOG_RUN_TIME_SUMMARY_PREFIX
            + " rank=%s world_size=%s total_exec_s=%.6f total_sync_s=%.6f exec_over_sync=%.6f",
            rank,
            world_size,
            total_exec_s,
            total_sync_s,
            ratio,
        )
        if total_sync_s > 0 and ratio <= 1.0:
            _log.debug(
                DTS_PERF_LOG_NOT_SUITABLE_FOR_PARALLEL_PREFIX
                + ": exec_over_sync=%.6f (<=1). Sync cost dominates.",
                ratio,
            )
        _ = t_run_wall_start
        _log.info("DistributedTaskScheduler.run done: rank=%s record_count=%s", rank, len(records))
        return records


class _DtsSingleWaveScheduler:
    """向后兼容构造：``disable_parallel=True`` → 本地全 rank 波次；``False`` → 跨 rank 并行波次。"""

    def __new__(
        cls,
        model: nn.Module,
        disable_parallel: bool = False,
        task_id_prefix: str = "",
    ) -> _DtsSingleWaveSchedulerBase:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if disable_parallel or world_size <= 1:
            return _DtsSequtentialWaveScheduler(model, task_id_prefix)
        return _DtsMultiRankParallelWaveScheduler(model, task_id_prefix)


@logger_setter("msmodelslim.core.runner.distributed_task_scheduler")
class DistributedTaskScheduler:
    """
    分波分布式任务调度器 - 任务依赖冲突自动分波执行。

    设计要点：
        - 内部维护多个单波调度器实例（称为「波次」）
        - 新任务只与【最后一个（当前）波次】的 dependencies 合集比较
        - 有交集则创建新波次持有该任务；无交集则加入当前波次
        - 各波次按顺序执行，波次内任务通过 DTS 并行执行
        - 单卡/多卡统一调用方式

    用法：
        scheduler = DistributedTaskScheduler(model)
        with scheduler:
            # Wave 0: 这些任务无冲突，在同一波次
            scheduler.submit(worker_fn, dependencies=["m1"])
            scheduler.submit(worker_fn, dependencies=["m2"])

            # task3 与 Wave 0 冲突（m1已在合集中），创建 Wave 1
            scheduler.submit(worker_fn, dependencies=["m1", "m3"])

            # task4 与 Wave 1 无冲突（deps=["m2"] 不在 Wave 1 合集中），加入 Wave 1
            scheduler.submit(worker_fn, dependencies=["m2", "m4"])

            records = scheduler.run()  # 顺序执行 Wave 0 → Wave 1
    """

    # 全局 disable_parallel 开关，默认 False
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
        """
        Args:
            model: 当前 rank 上的模型根模块。
            disable_parallel: 透传给内部单波调度器，禁用跨 rank 并行调度与同步对齐。
        """
        self.model = model
        self.disable_parallel = disable_parallel
        self._waves: List[_DtsSingleWaveSchedulerBase] = []
        self._closed = False
        self._next_submit_index: int = 0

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
        """
        提交任务，根据依赖与前缀冲突及 ``parallel`` 提交语义分配到现有波次或创建新波次。

        新波次条件：当前无波次，或与当前最后一波在 ``dependencies``（含前缀）或 ``parallel`` 上冲突；
        判定由 ``_DtsSingleWaveSchedulerBase.submission_conflicts_with_wave`` 统一完成。
        波次内执行类：``effective_local_only = scheduler.disable_parallel or scheduler._global_disable_parallel or (not parallel)`` 为真时使用
        :class:`_DtsSequtentialWaveScheduler`，否则 :class:`_DtsMultiRankParallelWaveScheduler`。
        """
        if self._closed:
            raise RuntimeError("DistributedTaskScheduler is closed")

        deps = list(dependencies or [])
        submit_index = int(self._next_submit_index)
        self._next_submit_index += 1
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        single_rank = world_size <= 1
        effective_local_only = single_rank or self.disable_parallel or self._global_disable_parallel or (not parallel)
        wave_parallel_key = bool(parallel)
        inner_parallel = not effective_local_only
        if self._must_start_new_wave(deps, wave_parallel_key):
            wave_idx = len(self._waves)
            if effective_local_only:
                new_wave = _DtsSequtentialWaveScheduler(self.model, task_id_prefix=f"w{wave_idx}_")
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
            new_wave._tasks[-1].spec.submit_index = submit_index
            self._waves.append(new_wave)
        else:
            self._waves[-1].submit(
                fn,
                args=args,
                kwargs=kwargs,
                dependencies=deps,
                sync_fn=sync_fn,
                parallel=inner_parallel,
                wave_parallel_key=wave_parallel_key,
            )
            self._waves[-1]._tasks[-1].spec.submit_index = submit_index
        return None

    def run(self) -> List[TaskExecutionRecord]:
        """
        顺序执行所有波次，返回所有任务的执行记录。

        执行顺序：
            - 各波次按创建顺序串行执行（Wave 0 → Wave 1 → Wave 2 ...）
            - 每个波次内部通过 DistributedTaskScheduler 并行执行
        """
        if not self._waves:
            return []

        _log = get_logger()
        _log.debug("DistributedTaskScheduler.run: wave_count=%s", len(self._waves))

        all_records: List[TaskExecutionRecord] = []
        for i, wave in enumerate(self._waves):
            _log.debug("Running wave %s/%s", i + 1, len(self._waves))
            # 每个波次在其 own with 上下文中执行
            with wave:
                records = wave.run()
            all_records.extend(records)
            _log.debug("Wave %s completed: %s records", i + 1, len(records))

        all_records.sort(key=lambda r: int(r.submit_index))
        _log.debug("All waves completed: total_records=%s", len(all_records))
        return all_records
