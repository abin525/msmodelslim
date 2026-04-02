#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
DistributedTaskScheduler 聚合入口
"""

from test.cases.core.runner.test_dts_scheduler_test_workers import (
    _run_sync_worker_fn,
    _run_disable_parallel_worker,
)
from test.cases.core.runner.test_dts_wave_scheduler import TestDistributedTaskScheduler
from test.cases.core.runner.test_dts_scheduler_execution_integration import (
    TestDistributedTaskSchedulerExecution,
    TestDistributedTaskSchedulerEdgeCases,
    TestDistributedTaskSchedulerIntegration,
)
from test.cases.core.runner.test_dts_module_sync_registry import TestModuleSyncRegistry
from test.cases.core.runner.test_dts_default_sync_multiprocess import TestSyncFunctions
from test.cases.core.runner.test_dts_module_sync_common import TestModuleSyncCommonModules
from test.cases.core.runner.test_dts_wave_sync_api import TestDistributedTaskSchedulerSync
from test.cases.core.runner.test_dts_queue_and_parallel import (
    TestDistributedTaskSchedulerQueue,
    TestSharedTaskParallelControl,
)

__all__ = [
    '_run_sync_worker_fn',
    '_run_disable_parallel_worker',
    'TestDistributedTaskScheduler',
    'TestDistributedTaskSchedulerExecution',
    'TestDistributedTaskSchedulerEdgeCases',
    'TestDistributedTaskSchedulerIntegration',
    'TestModuleSyncRegistry',
    'TestSyncFunctions',
    'TestModuleSyncCommonModules',
    'TestDistributedTaskSchedulerSync',
    'TestDistributedTaskSchedulerQueue',
    'TestSharedTaskParallelControl',
]
