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
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import distributed as dist
from torch import nn

from msmodelslim.utils.logging import logger_setter, get_logger

# ---------------------------------------------------------------------------
# 分布式任务并行调度器（DistributedTaskScheduler）
# ---------------------------------------------------------------------------
#
# 用途
#   在多卡 ``torch.distributed`` 环境下，将「任务构建 → 执行 → 同步」拆成可复用流程：
#   - 对外提交任务仅需提供 dependencies/worker_fn/sync_fn/payload；
#     调度器内部生成 task_id 并维护同步顺序（无需调用方构造 descriptor 对象）。
#   - 执行函数/同步函数在本 rank 本地持有（不需要、也不应该跨进程传递）。
#   - 单卡（world_size==1）与多卡共用同一套 ``with / submit / run`` 调用方式，降低编程复杂度。
#
# 基本用法（单卡或多卡代码一致）
#
#   def worker_fn(payload: Any, exec_context: dict) -> Any:
#       model = exec_context["model"]
#       rank = exec_context["rank"]
#       world_size = exec_context["world_size"]
#       # 根据 payload 执行具体逻辑，例如对某子模块做 forward
#       ...
#
#   scheduler = DistributedTaskScheduler(model=model)
#   with scheduler:
#       scheduler.submit(
#           dependencies=["m1"],
#           payload={...},
#           worker_fn=worker_fn,
#           sync_fn=my_sync,  # optional
#       )
#       records = scheduler.run()
#
#   ``run()`` 返回 ``List[TaskExecutionRecord]``，含 ``executor_rank``（实际执行该任务的 rank）。
#
# 多卡执行（DP-only）
#   - 所有任务均视为 shared：默认仅一个 owner rank 执行（共享队列抢跑；无队列时按 ``idx % world_size`` 指派），
#     并在同步阶段按提交顺序对齐到其他 rank。
#
# 共享队列（多进程 spawn 场景）
#   父进程在 ``mp.spawn`` 前创建 ``multiprocessing.Queue``，经 ``DPLayerWiseRunner`` 在子进程内调用
#   ``set_distributed_task_work_queue(queue)`` 注入；各 rank 从队列取任务索引，仅 rank0 负责入队
#   任务 id 与 ``None`` 结束哨兵。若未注入队列，则 shared 任务按 ``idx % world_size`` 轮询指定 owner（``idx`` 为任务在 ``_tasks`` 中的下标）。
#
# 同步阶段
#   - 若 ``sync_fn`` 非空：由其在各 rank 上按任务顺序调用（需自行保证集合通信顺序一致）。
#   - 否则：按 ``dependencies`` 解析模块，经 ``ModuleSyncRegistry`` 做类级注册 → 默认 noop 同步。
#
# ---------------------------------------------------------------------------

# 共享队列 ``queue.get`` 超时（秒），避免进程间异常时无限阻塞。
DISTRIBUTED_TASK_QUEUE_GET_TIMEOUT_S = 300

# 由 runner 在 spawn 前创建后注入子进程，供 scheduler 共享任务抢占使用。
_DISTRIBUTED_TASK_WORK_QUEUE: Optional[Any] = None


def set_distributed_task_work_queue(q: Optional[Any]) -> None:
    """在分布式 worker 进程内注册共享任务队列（仅 ``mp.spawn`` 子进程路径，由 ``DPLayerWiseRunner`` 调用）。"""
    global _DISTRIBUTED_TASK_WORK_QUEUE
    _DISTRIBUTED_TASK_WORK_QUEUE = q


def get_distributed_task_work_queue() -> Optional[Any]:
    """返回当前进程已注入的共享队列；未注入时返回 ``None``（shared 任务按 ``idx % world_size`` 轮询指定 owner）。"""
    return _DISTRIBUTED_TASK_WORK_QUEUE


def clear_distributed_task_work_queue() -> None:
    """清理当前进程的共享队列引用（通常在 worker ``finally`` 中调用）。"""
    global _DISTRIBUTED_TASK_WORK_QUEUE
    _DISTRIBUTED_TASK_WORK_QUEUE = None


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


@dataclass
class Task:
    """DTS 内部管理的任务对象：描述符 + 执行函数 + 同步函数（均为本地对象，不跨进程传递）。"""

    spec: _TaskSpec
    sync_fn: Optional[Callable[[_TaskSpec, "TaskExecutionRecord", "TaskSyncContext"], Any]] = None


@dataclass
class TaskExecutionRecord:
    """单次 ``run()`` 内每个任务在各 rank 侧可见的执行结果摘要。"""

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
    """同步阶段传入 ``sync_fn`` / 注册表同步函数的上下文。"""

    model: nn.Module
    rank: int
    world_size: int


class ModuleSyncRegistry:
    """按 ``nn.Module`` 类型解析同步函数；未命中类型时使用 ``set_default_sync_fn`` 注册的默认实现。

    优先级：``Task.sync_fn``（在 ``DistributedTaskSchedulerImpl._sync_task`` 中优先） >
    依赖路径解析出的模块类型 > 默认 noop。
    """

    _type_sync_fns: Dict[type, Callable[[_TaskSpec, TaskExecutionRecord, TaskSyncContext, nn.Module], Any]] = {}
    _default_sync_fn: Optional[
        Callable[[_TaskSpec, TaskExecutionRecord, TaskSyncContext, Optional[nn.Module]], Any]
    ] = None

    @classmethod
    def register_type(cls, module_cls: type, sync_fn: Callable[[_TaskSpec, TaskExecutionRecord, TaskSyncContext, nn.Module], Any]) -> None:
        """为某 ``nn.Module`` 子类注册同步回调（如某类量化层在 owner rank 物化后需 broadcast）。"""
        cls._type_sync_fns[module_cls] = sync_fn

    @classmethod
    def set_default_sync_fn(
        cls,
        sync_fn: Callable[[_TaskSpec, TaskExecutionRecord, TaskSyncContext, Optional[nn.Module]], Any],
    ) -> None:
        """设置未命中任何 ``register_type`` 时的默认同步函数（本模块启动时设为 noop）。"""
        cls._default_sync_fn = sync_fn

    @classmethod
    def resolve(cls, module: Optional[nn.Module]):
        """根据模块实例选择同步函数；``module is None`` 时返回默认同步函数。"""
        if module is None:
            return cls._default_sync_fn
        for module_cls, sync_fn in cls._type_sync_fns.items():
            if isinstance(module, module_cls):
                return sync_fn
        return cls._default_sync_fn


def _default_module_state_sync(
    task: _TaskSpec,
    record: TaskExecutionRecord,
    sync_ctx: TaskSyncContext,
    module: Optional[nn.Module] = None,
) -> None:
    """默认模块状态同步：按 owner rank 同步当前模块的直接参数与缓冲区（recurse=False）。"""
    _ = task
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


ModuleSyncRegistry.set_default_sync_fn(_default_module_state_sync)


@logger_setter("msmodelslim.core.runner.distributed_task_scheduler")
class DistributedTaskSchedulerImpl:
    """DP-only 分布式任务调度实现：在 ``with`` 上下文中 ``submit`` 任务并 ``run``。

    设计要点：
        - 执行函数在提交任务时绑定（每个任务可不同），签名 ``(task, exec_context)``，
          ``exec_context`` 含 ``model`` / ``rank`` / ``world_size``。
        - 多卡时所有任务均视为 shared：通过共享队列抢跑；无队列时按 ``idx % world_size`` 轮询指定 owner。
        - ``run()`` 末尾对 ``self._tasks`` 顺序逐条调用 ``_sync_task``，保证各 rank 同步顺序一致。
        - 同步优先级：``task.sync_fn`` > ``module.__distributed_sync__(task, record, sync_ctx)`` > ``ModuleSyncRegistry``。
    """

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
        task_id_prefix: str = "",
    ) -> None:
        """
        Args:
            model: 当前 rank 上的模型根模块。
            disable_parallel: 禁用跨 rank 并行调度与同步对齐。
                - False(默认): shared 任务保持现有“owner-only / 队列抢跑 / idx%world_size 轮询”语义，并在同步阶段执行 `_sync_task`。
                - True: 所有 rank 都执行 shared 任务，并跳过 `_sync_task`（不做跨 rank 同步对齐）。
        """
        self.model = model
        self.disable_parallel = disable_parallel
        self._tasks: List[Task] = []
        self._task_id_prefix = str(task_id_prefix or "")
        # task_id 由 DTS 内部生成：disable_parallel=False 多卡下各 rank submit 顺序一致 → 序号自然一致
        self._next_task_seq: int = 0
        # submit_index：DistributedTaskScheduler(wave 外层) 会覆盖写入；Impl 单独使用时保持本地递增。
        self._next_submit_index: int = 0
        self._closed = False

    def __enter__(self) -> "DistributedTaskSchedulerImpl":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _ = (exc_type, exc, tb)
        self._closed = True

    def submit(
        self,
        fn: Callable[..., Any],
        /,
        *args: Any,
        dependencies: Optional[List[str]] = None,
        sync_fn: Optional[Callable[[_TaskSpec, "TaskExecutionRecord", "TaskSyncContext"], Any]] = None,
        **kwargs: Any,
    ) -> None:
        """追加任务；须在 ``run()`` 前于 ``with`` 块内调用。退出 ``with`` 后不可再 ``submit``。

        Args:
            dependencies: 任务依赖路径列表；用于分波与同步阶段模块定位。默认 ``[]``。
            fn: 待执行的可调用对象。
            args/kwargs: 传入 ``fn`` 的参数；DTS 执行时直接调用 ``fn(*args, **kwargs)``。
            sync_fn: 可选同步函数，签名 ``(task_spec, record, sync_ctx) -> Any``。
        """
        if self._closed:
            raise RuntimeError("scheduler is closed")
        # 生成内部 task_id（忽略调用方业务 id）
        internal_id = f"{self._task_id_prefix}t{self._next_task_seq}"
        self._next_task_seq += 1
        submit_index = int(self._next_submit_index)
        self._next_submit_index += 1
        spec = _TaskSpec(
            submit_index=submit_index,
            task_id=internal_id,
            dependencies=list(dependencies or []),
            fn=fn,
            args=tuple(args),
            kwargs=dict(kwargs),
        )
        self._tasks.append(Task(spec=spec, sync_fn=sync_fn))
        return None

    def _execute_local_task(self, task: Task, rank: int, world_size: int) -> Tuple[Any, float]:
        """在本 rank 调用任务的 ``fn``，并返回执行耗时（秒）。"""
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
        shared_task_indices: List[int],
        queue: Optional[Any],
        rank: int,
        world_size: int,
        local_results: Dict[str, Any],
        local_exec_rank: Dict[str, int],
        local_exec_time_s: Dict[str, float],
        execute_shared_on_all_ranks: bool = False,
    ) -> None:
        """仅处理全 rank 可执行（shared）任务。

        语义由 `execute_shared_on_all_ranks` 控制：
        - False: 保持现有行为（共享队列抢跑；无队列时按 ``idx % world_size`` 轮询指定 owner）
        - True: 所有 rank 都执行 shared 任务，但由调用方决定是否跳过同步对齐。
        """
        if not shared_task_indices:
            return
        if execute_shared_on_all_ranks:
            # 禁用 inter-rank 并行语义：shared 在所有 rank 执行。
            # 为了让后续 owner_map(all_gather_object) 稳定，固定 local_exec_rank 为确定常量。
            for i in shared_task_indices:
                task = self._tasks[i]
                spec = task.spec
                out, dur = self._execute_local_task(task, rank, world_size)
                local_results[spec.task_id] = out
                local_exec_time_s[spec.task_id] = dur
                local_exec_rank[spec.task_id] = 0
            return
        _log = get_logger()
        _log.debug("run multi-rank shared execution: rank=%s queue=%s shared_count=%s", rank, queue is not None, len(shared_task_indices))
        if queue is not None:
            # rank0 投递 shared 任务在 _tasks 中的下标；再投递 world_size 个 None 作为结束哨兵。
            if rank == 0:
                for i in shared_task_indices:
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
            for i in shared_task_indices:
                task = self._tasks[i]
                owner = i % world_size
                if rank == owner:
                    out, dur = self._execute_local_task(task, rank, world_size)
                    spec = task.spec
                    local_results[spec.task_id] = out
                    local_exec_time_s[spec.task_id] = dur
                    local_exec_rank[spec.task_id] = owner

    def _merge_owner_map_multirank(self, local_exec_rank: Dict[str, int], world_size: int, rank: int) -> Dict[str, int]:
        """对各 rank 的 ``local_exec_rank`` 做 ``all_gather_object`` 并合并为全局 ``task_id -> executor_rank``。"""
        gathered_exec: List[Optional[Dict[str, int]]] = [None] * world_size
        dist.all_gather_object(gathered_exec, local_exec_rank)
        owner_map: Dict[str, int] = {}
        for d in gathered_exec:
            if d:
                owner_map.update(d)
        return owner_map

    def _merge_exec_time_map_multirank(
        self, local_exec_time_s: Dict[str, float], world_size: int, rank: int
    ) -> Dict[str, float]:
        """对各 rank 的 ``local_exec_time_s`` 做 ``all_gather_object`` 并合并为全局 ``task_id -> exec_time_s``。"""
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
        """同步阶段：按提交顺序对每条任务调用 ``_sync_task``，返回执行记录列表。"""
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

    def run(self) -> List[TaskExecutionRecord]:
        """执行已 ``submit`` 的任务并返回记录列表。

        单卡：顺序本地执行。多卡：所有任务均视为 shared，通过 ``_execute_all_rank_tasks`` 执行，
        再 ``_merge_owner_map_multirank`` 合并执行者映射，最后 ``_sync_all_task`` 同步。

        注意：共享队列路径下 ``queue.get`` 使用 ``DISTRIBUTED_TASK_QUEUE_GET_TIMEOUT_S`` 超时，避免无限阻塞。
        """
        if not self._tasks:
            return []

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        _log = get_logger()
        _log.info(
            "DistributedTaskScheduler.run start: rank=%s world_size=%s task_count=%s",
            rank,
            world_size,
            len(self._tasks),
        )

        # 合并构造时参数与全局配置
        effective_disable_parallel = self.disable_parallel or self._global_disable_parallel

        # multi-rank 且启用并行语义时，要求各 rank 的 submit 数量一致（否则 task_id 序号/同步顺序无法保证）
        if world_size > 1 and not effective_disable_parallel:
            gathered_counts: List[Optional[int]] = [None] * world_size
            dist.all_gather_object(gathered_counts, int(len(self._tasks)))
            if len(set(gathered_counts)) != 1:
                raise RuntimeError(
                    "DTS submit mismatch across ranks when disable_parallel=False. "
                    f"rank={rank} gathered_task_counts={gathered_counts}"
                )

        if world_size == 1:
            _log.info("run stage(single-rank): execute local tasks")
            local_results, owner_map, exec_time_map = self._run_single_rank(0, 1)
            skip_sync_task_ids: set[str] = set()
            if effective_disable_parallel:
                skip_sync_task_ids = {t.spec.task_id for t in self._tasks}
        else:
            shared_indices = list(range(len(self._tasks)))
            shared_count = len(shared_indices)
            local_results: Dict[str, Any] = {}
            local_exec_rank: Dict[str, int] = {}
            local_exec_time_s: Dict[str, float] = {}
            queue = get_distributed_task_work_queue()
            execute_shared_on_all_ranks = effective_disable_parallel
            shared_executed_count = shared_count if execute_shared_on_all_ranks else sum(
                1 for i in shared_indices if (i % world_size) == rank
            )
            _log.info(
                "run stage(multi-rank): execute shared tasks count=%s executed_on_this_rank=%s queue=%s disable_parallel=%s",
                shared_count,
                shared_executed_count,
                queue is not None,
                effective_disable_parallel,
            )
            self._execute_all_rank_tasks(
                shared_indices,
                queue,
                rank,
                world_size,
                local_results,
                local_exec_rank,
                local_exec_time_s,
                execute_shared_on_all_ranks=execute_shared_on_all_ranks,
            )
            owner_map = self._merge_owner_map_multirank(local_exec_rank, world_size, rank)
            exec_time_map = self._merge_exec_time_map_multirank(local_exec_time_s, world_size, rank)
            if effective_disable_parallel:
                skip_sync_task_ids = {self._tasks[idx].spec.task_id for idx in shared_indices}
            else:
                skip_sync_task_ids = set()

        skip_sync_count = len(skip_sync_task_ids)
        _log.info(
            "run stage(sync): synchronize task results skip_sync_count=%s",
            skip_sync_count,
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
            "DTS run time summary: rank=%s world_size=%s total_exec_s=%.6f total_sync_s=%.6f exec_over_sync=%.6f",
            rank,
            world_size,
            total_exec_s,
            total_sync_s,
            ratio,
        )
        if total_sync_s > 0 and ratio <= 1.0:
            _log.debug(
                "DTS not suitable for parallel: exec_over_sync=%.6f (<=1). Sync cost dominates.",
                ratio,
            )
        _log.info("DistributedTaskScheduler.run done: rank=%s record_count=%s", rank, len(records))
        return records

    def _sync_task(self, task: Task, record: TaskExecutionRecord, sync_ctx: TaskSyncContext) -> None:
        """单条任务同步：task.sync_fn > module.__distributed_sync__ > ModuleSyncRegistry。"""
        if task.sync_fn is not None:
            task.sync_fn(task.spec, record, sync_ctx)
            return

        modules: List[Optional[nn.Module]] = []
        if task.spec.dependencies:
            for dep in task.spec.dependencies:
                module = self.model.get_submodule(dep)
                modules.append(module)
        else:
            modules = [None]

        for module in modules:
            if module is not None:
                instance_sync_fn = getattr(module, "__distributed_sync__", None)
                if callable(instance_sync_fn):
                    instance_sync_fn(task.spec, record, sync_ctx)
                    continue
            sync_fn = ModuleSyncRegistry.resolve(module)
            if sync_fn is not None:
                sync_fn(task.spec, record, sync_ctx, module)


@logger_setter("msmodelslim.core.runner.distributed_task_scheduler")
class DistributedTaskScheduler:
    """
    分波分布式任务调度器 - 任务依赖冲突自动分波执行。

    设计要点：
        - 内部维护多个 DistributedTaskSchedulerImpl 实例（称为"波次"）
        - 新任务只与【最后一个（当前）波次】的 dependencies 合集比较
        - 有交集则创建新波次持有该任务；无交集则加入当前波次
        - 各波次按顺序执行，波次内任务通过 DTS 并行执行
        - 单卡/多卡统一调用方式

    用法：
        scheduler = DistributedTaskScheduler(model)
        with scheduler:
            # Wave 0: 这些任务无冲突，在同一波次
            scheduler.submit(dependencies=["m1"], worker_fn=worker_fn)
            scheduler.submit(dependencies=["m2"], worker_fn=worker_fn)

            # task3 与 Wave 0 冲突（m1已在合集中），创建 Wave 1
            scheduler.submit(dependencies=["m1", "m3"], worker_fn=worker_fn)

            # task4 与 Wave 1 无冲突（deps=["m2"] 不在 Wave 1 合集中），加入 Wave 1
            scheduler.submit(dependencies=["m2", "m4"], worker_fn=worker_fn)

            records = scheduler.run()  # 顺序执行 Wave 0 → Wave 1
    """

    # 全局 disable_parallel 开关，默认 False
    _global_disable_parallel: bool = False

    @classmethod
    def set_global_disable_parallel(cls, val: bool) -> None:
        """设置全局 disable_parallel 标志，由模型适配器按需调用。"""
        cls._global_disable_parallel = val
        # 同步设置到 Impl，以保证行为一致
        DistributedTaskSchedulerImpl._global_disable_parallel = val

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
            disable_parallel: 透传给内部 DistributedTaskSchedulerImpl，禁用跨 rank 并行调度与同步对齐。
        """
        self.model = model
        self.disable_parallel = disable_parallel
        self._waves: List[DistributedTaskSchedulerImpl] = []
        self._current_wave_deps: set[str] = set()
        self._closed = False
        self._next_submit_index: int = 0

    @staticmethod
    def _dependency_conflicts(dep_a: str, dep_b: str) -> bool:
        """判断两条依赖路径是否冲突（同路径或一方为另一方的前缀路径）。"""
        a = (dep_a or "").strip().strip(".")
        b = (dep_b or "").strip().strip(".")
        if not a or not b:
            return False
        if a == b:
            return True
        return a.startswith(b + ".") or b.startswith(a + ".")

    def _dependencies_conflict_with_current_wave(self, deps: List[str]) -> bool:
        """新任务 deps 是否与当前波次 deps 集合冲突（含前缀冲突）。"""
        if not deps or not self._current_wave_deps:
            return False
        for d in deps:
            for existing in self._current_wave_deps:
                if self._dependency_conflicts(d, existing):
                    return True
        return False

    def __enter__(self) -> "DistributedTaskScheduler":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _ = (exc_type, exc, tb)
        self._closed = True

    def _has_conflict(self, deps: List[str]) -> bool:
        """
        检测新任务是否与【当前（最后一个）波次】存在依赖冲突。

        冲突定义：新任务的 dependencies 与【当前波次】所有任务的 dependencies 合集有交集。

        示例：
            波次序列：
            - Wave 0: TaskA(deps=["m1", "m2"]), TaskB(deps=["m3"])
                      当前波次 deps 合集：{"m1", "m2", "m3"}

            新任务 TaskC(deps=["m1", "m4"])：
            - {"m1", "m4"} ∩ {"m1", "m2", "m3"} = {"m1"} ≠ ∅
            - → 冲突，创建 Wave 1，新合集 = {"m1", "m4"}

            新任务 TaskD(deps=["m5"])：
            - {"m5"} ∩ {"m1", "m4"} = ∅
            - → 无冲突，加入当前波次（Wave 1），合集更新为 {"m1", "m4", "m5"}
        """
        if not self._waves:
            return True  # 第一个任务，需要创建第一个波次
        return self._dependencies_conflict_with_current_wave(deps)

    def submit(
        self,
        fn: Callable[..., Any],
        /,
        *args: Any,
        dependencies: Optional[List[str]] = None,
        sync_fn: Optional[Callable[[_TaskSpec, "TaskExecutionRecord", "TaskSyncContext"], Any]] = None,
        **kwargs: Any,
    ) -> None:
        """
        提交任务，根据冲突检测结果分配到现有波次或创建新波次。

        冲突检测逻辑：
            - 新任务只与【最后一个（当前）波次】的 dependencies 合集比较
            - 有交集则创建新波次持有该任务
            - 无交集则加入当前波次
        """
        if self._closed:
            raise RuntimeError("DistributedTaskScheduler is closed")

        deps = list(dependencies or [])
        submit_index = int(self._next_submit_index)
        self._next_submit_index += 1
        if self._has_conflict(deps):
            # 创建新波次
            wave_idx = len(self._waves)
            new_wave = DistributedTaskSchedulerImpl(
                self.model,
                disable_parallel=self.disable_parallel,
                task_id_prefix=f"w{wave_idx}_",
            )
            new_wave.submit(
                fn,
                *args,
                dependencies=deps,
                sync_fn=sync_fn,
                **kwargs,
            )
            # 将 submit_index 写入刚刚 append 的最后一个 task
            new_wave._tasks[-1].spec.submit_index = submit_index
            self._waves.append(new_wave)
            self._current_wave_deps = set(deps)
        else:
            # 加入当前波次
            self._waves[-1].submit(
                fn,
                *args,
                dependencies=deps,
                sync_fn=sync_fn,
                **kwargs,
            )
            self._waves[-1]._tasks[-1].spec.submit_index = submit_index
            self._current_wave_deps.update(deps)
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
