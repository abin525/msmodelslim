#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""DTS 内部符号入口（仅供测试/内部代码显式导入）。"""

from msmodelslim.utils.distributed.task_scheduler.backend.wave import (
    _DtsMultiRankParallelWaveScheduler,
    _DtsSequentialWaveScheduler,
)
from msmodelslim.utils.distributed.task_scheduler.models import _TaskSpec
from msmodelslim.utils.distributed.task_scheduler.sync import _default_module_state_sync

__all__ = [
    "_TaskSpec",
    "_default_module_state_sync",
    "_DtsMultiRankParallelWaveScheduler",
    "_DtsSequentialWaveScheduler",
]
