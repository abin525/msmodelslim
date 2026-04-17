#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""兼容聚合导出：新代码请按领域从子模块导入。"""

import time

from torch import distributed as dist

from msmodelslim.utils.logging import get_logger

from msmodelslim.utils.distributed.task_scheduler.backend import DTSBackend, WaveDTSBackend
from msmodelslim.utils.distributed.task_scheduler.backend.wave import (
    _DtsMultiRankParallelWaveScheduler,
    _DtsSequentialWaveScheduler,
    _DtsSingleWaveSchedulerBase,
)
from msmodelslim.utils.distributed.task_scheduler.constants import (
    DISTRIBUTED_TASK_QUEUE_GET_TIMEOUT_S,
    DTS_PERF_LOG_NOT_SUITABLE_FOR_PARALLEL_PREFIX,
    DTS_PERF_LOG_RUN_TIME_SUMMARY_PREFIX,
    DTS_PERF_LOG_SPEEDUP_RATIO_PREFIX,
    DTS_PERF_LOG_SPEEDUP_SKIPPED_PREFIX,
    DTS_USER_LOG_PREFIX,
    clear_distributed_task_work_queue,
    get_distributed_task_work_queue,
    set_distributed_task_work_queue,
)
from msmodelslim.utils.distributed.task_scheduler.models import (
    Task,
    TaskExecutionRecord,
    TaskSyncContext,
    _TaskSpec,
)
from msmodelslim.utils.distributed.task_scheduler.payload import (
    normalize_hash_value,
    stable_callable_identifier,
    task_semantic_hash,
    validate_dependency_paths,
    wave_semantic_hash,
)
from msmodelslim.utils.distributed.task_scheduler.scheduler import DistributedTaskScheduler
from msmodelslim.utils.distributed.task_scheduler.sync import (
    DTSMixin,
    broadcast_tensor_process_group_safe,
    default_module_state_sync,
    _broadcast_tensor_process_group_safe,
    _default_module_state_sync,
)

# 旧下划线命名（含 UT / 外部脚本）
_normalize_hash_value = normalize_hash_value
_stable_callable_identifier = stable_callable_identifier
_task_semantic_hash = task_semantic_hash
_validate_dependency_paths = validate_dependency_paths
_wave_semantic_hash = wave_semantic_hash

__all__ = [
    "DISTRIBUTED_TASK_QUEUE_GET_TIMEOUT_S",
    "DTS_USER_LOG_PREFIX",
    "DTS_PERF_LOG_RUN_TIME_SUMMARY_PREFIX",
    "DTS_PERF_LOG_NOT_SUITABLE_FOR_PARALLEL_PREFIX",
    "DTS_PERF_LOG_SPEEDUP_RATIO_PREFIX",
    "DTS_PERF_LOG_SPEEDUP_SKIPPED_PREFIX",
    "DTSBackend",
    "DTSMixin",
    "DistributedTaskScheduler",
    "Task",
    "TaskExecutionRecord",
    "TaskSyncContext",
    "WaveDTSBackend",
    "_DtsMultiRankParallelWaveScheduler",
    "_DtsSequentialWaveScheduler",
    "_DtsSingleWaveSchedulerBase",
    "_TaskSpec",
    "_broadcast_tensor_process_group_safe",
    "_default_module_state_sync",
    "_normalize_hash_value",
    "_stable_callable_identifier",
    "_task_semantic_hash",
    "_validate_dependency_paths",
    "_wave_semantic_hash",
    "broadcast_tensor_process_group_safe",
    "clear_distributed_task_work_queue",
    "default_module_state_sync",
    "dist",
    "get_distributed_task_work_queue",
    "get_logger",
    "normalize_hash_value",
    "set_distributed_task_work_queue",
    "stable_callable_identifier",
    "task_semantic_hash",
    "time",
    "validate_dependency_paths",
    "wave_semantic_hash",
]
