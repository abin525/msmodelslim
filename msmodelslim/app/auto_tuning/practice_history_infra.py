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
from abc import ABC, abstractmethod
from typing import List, Optional

from pydantic import BaseModel

from msmodelslim.core.practice import PracticeConfig
from msmodelslim.core.tune_strategy import EvaluateResult


class TuningHistory(BaseModel):
    practice: PracticeConfig
    evaluation: EvaluateResult


class TuningHistoryManagerInfra(ABC):
    @abstractmethod
    def append_history(self, database: str, history: TuningHistory) -> None:
        ...
    
    @abstractmethod
    def clear_history_from_index(self, database: str, hist_idx: int) -> None:
        """
        Clear history records from the specified index onwards.
        This will remove all records starting from hist_idx (inclusive) and delete
        corresponding practice files.
        
        Args:
            database: str, the path to the history database directory
            hist_idx: int, the index from which to start clearing (0-based).
                     If hist_idx=0, all history will be cleared.
                     If hist_idx=2, records at index 2 and onwards will be cleared.
        """
        ...
    
    @abstractmethod
    def load_history_by_index(self, database: str, hist_idx: int) -> Optional[TuningHistory]:
        """
        Load a specific tuning history record by index (iteration count).
        First gets the practice_id from history.yaml at the specified index,
        then loads the corresponding practice config file.
        
        Args:
            database: str, the path to the history database directory
            hist_idx: int, the index (0-based) of the history record to load
            
        Returns:
            Optional[TuningHistory]: The tuning history record if found, None otherwise
        """
        ...