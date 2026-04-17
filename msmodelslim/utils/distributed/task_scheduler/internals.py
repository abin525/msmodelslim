#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""DTS 内部符号入口（仅供测试/内部代码显式导入）。"""

from msmodelslim.utils.distributed.task_scheduler.backend.wave import (
    _DtsMultiRankParallelWaveScheduler,
    _DtsSequentialWaveScheduler,
)
from msmodelslim.utils.distributed.task_scheduler.sync import default_module_state_sync
from msmodelslim.utils.distributed.task_scheduler.types import _TaskSpec

__all__ = [
    "_TaskSpec",
    "default_module_state_sync",
    "_DtsMultiRankParallelWaveScheduler",
    "_DtsSequentialWaveScheduler",
]
