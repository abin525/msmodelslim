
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
from typing import Optional

from msmodelslim.core.practice import PracticeConfig
from msmodelslim.core.tune_strategy import EvaluateResult
from .evaluation_service_infra import EvaluateServiceConfig


class TuningAccuracyInfra(ABC):
    """
    Abstract interface for tuning accuracy operations.
    Provides methods for accuracy retrieval and storage.
    """
    
    @abstractmethod
    def get_accuracy(self, practice: PracticeConfig) -> Optional[EvaluateResult]:
        """
        Get accuracy from history for the given practice.
        
        Args:
            practice: PracticeConfig, the practice config
            
        Returns:
            Optional[EvaluateResult]: The evaluation result if found, None otherwise
        """
        ...
    
    @abstractmethod
    def append_accuracy(self, practice: PracticeConfig, evaluation: EvaluateResult) -> None:
        """
        Append an accuracy record to the database.
        Accuracy records are append-only (never deleted).
        
        Args:
            practice: PracticeConfig, the practice config
            evaluation: EvaluateResult, the evaluation result
        """
        ...
    
    @abstractmethod
    def count_available_accuracy(self) -> int:
        """
        Count the number of available accuracy records for the current evaluation config.
        Returns 0 if the current evaluation_md5 does not exist in the accuracy cache.
        
        Returns:
            int: The number of available accuracy records for the current evaluation config
        """
        ...


class TuningAccuracyManagerInfra(ABC):
    """
    Abstract interface for loading tuning accuracy manager.
    """
    
    @abstractmethod
    def load_accuracy(self, database: str, evaluation_config: EvaluateServiceConfig) -> TuningAccuracyInfra:
        """
        Load tuning accuracy from the specified database path.
        
        Args:
            database: str, the path to the history database directory
            evaluation_config: EvaluateServiceConfig, the evaluation configuration
            
        Returns:
            TuningAccuracyInfra: The tuning accuracy instance
            
        Raises:
            RuntimeError: If failed to create or load accuracy database
        """
        ...
