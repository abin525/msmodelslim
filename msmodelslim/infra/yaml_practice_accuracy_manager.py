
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
from pathlib import Path
from typing import Dict, Optional

from pydantic import BaseModel, ConfigDict

from msmodelslim.app.auto_tuning import TuningAccuracyManagerInfra, TuningAccuracyInfra
from msmodelslim.app.auto_tuning.evaluation_service_infra import EvaluateServiceConfig
from msmodelslim.core.practice import PracticeConfig
from msmodelslim.core.tune_strategy import EvaluateResult
from msmodelslim.utils.hash import calculate_md5
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import (
    get_write_directory,
)
from msmodelslim.utils.yaml_database import YamlDatabase


class YamlDatabaseAccuracy(BaseModel):
    accuracy_database: YamlDatabase  # Accuracy database: manages accuracy.yaml

    model_config = ConfigDict(arbitrary_types_allowed=True)


class YamlTuningAccuracy(TuningAccuracyInfra):
    """
    YAML-based implementation of TuningAccuracyInfra.
    Manages accuracy.yaml (accuracy records).
    Accuracy records are stored with both evaluation_md5 and practice_md5 as keys.
    """
    
    def __init__(self, database: str, evaluation_config: EvaluateServiceConfig):
        """
        Initialize YamlTuningAccuracy.
        
        Args:
            database: str, the path to the history database directory
            evaluation_config: EvaluateServiceConfig, the evaluation configuration
        """
        self.database = database
        get_write_directory(database)
        self.history_dir = Path(database)
        
        # Calculate and store evaluation_md5 at initialization
        self._current_evaluation_md5 = calculate_md5(evaluation_config)
        
        # Initialize database
        accuracy_database_dir = self.history_dir
        self._database_accuracy = YamlDatabaseAccuracy(
            accuracy_database=YamlDatabase(
                config_dir=accuracy_database_dir,
                read_only=False,
            ),
        )
        
        # Load accuracy cache into memory
        # Structure: {evaluation_md5-practice_md5: evaluation_dict}
        self._accuracy_cache: Dict[str, Dict] = self._load_accuracy_database()
    
    def _load_accuracy_database(self) -> Dict[str, Dict]:
        """
        Load accuracy data from accuracy database interface.
        Expected format: {evaluation_md5-practice_md5: evaluation_dict}
        """
        accuracy_database = self._database_accuracy.accuracy_database
        accuracy_key = "accuracy"
        
        if accuracy_key not in accuracy_database:
            get_logger().debug("Accuracy database key %r does not exist. Starting with empty cache.", accuracy_key)
            return {}
        
        try:
            content = accuracy_database[accuracy_key]
            if content is None:
                return {}
            
            if not isinstance(content, dict):
                get_logger().warning("Accuracy database content is not a dict. Starting with empty cache.")
                return {}
            
            # Validate and return the content in expected format
            # Format: {evaluation_md5-practice_md5: evaluation_dict}
            validated_content = {}
            for composite_key, evaluation_dict in content.items():
                if not isinstance(evaluation_dict, dict):
                    get_logger().warning(
                        "Invalid format in accuracy database for key %r: value is not a dict. Skipping.",
                        composite_key
                    )
                    continue
                
                if "accuracies" not in evaluation_dict:
                    get_logger().warning(
                        "Invalid format in accuracy database for key %r: "
                        "evaluation_dict is missing 'accuracies' field. Skipping.",
                        composite_key
                    )
                    continue
                
                validated_content[composite_key] = evaluation_dict
            
            return validated_content
        except Exception as e:
            get_logger().debug("Failed to load accuracy cache from database: %s. Starting with empty cache.", e)
            return {}
    
    def get_accuracy(self, practice: PracticeConfig) -> Optional[EvaluateResult]:
        """
        Get accuracy from history for the given practice.
        Uses the evaluation_md5 stored at initialization.
        """
        practice_md5 = calculate_md5(practice)
        composite_key = f"{self._current_evaluation_md5}-{practice_md5}"
        
        if composite_key not in self._accuracy_cache:
            return None
        
        evaluation_dict = self._accuracy_cache[composite_key]
        return EvaluateResult.model_validate(evaluation_dict)
    
    def append_accuracy(self, practice: PracticeConfig, evaluation: EvaluateResult) -> None:
        """
        Append an accuracy record to the database.
        Accuracy records are append-only (never deleted).
        Uses the evaluation_md5 stored at initialization.
        """
        practice_md5 = calculate_md5(practice)
        composite_key = f"{self._current_evaluation_md5}-{practice_md5}"
        
        if composite_key in self._accuracy_cache:
            get_logger().warning(
                "Overwriting existing accuracy data for evaluation_md5 %r and practice_md5 %r. "
                "Previous accuracy data will be replaced with new evaluation result.",
                self._current_evaluation_md5, practice_md5
            )
        
        evaluation_dict = evaluation.model_dump()
        self._accuracy_cache[composite_key] = evaluation_dict
        self._database_accuracy.accuracy_database["accuracy"] = self._accuracy_cache
        
        get_logger().debug("Saved accuracy record for evaluation_md5 %r and practice_md5 %r", self._current_evaluation_md5, practice_md5)
    
    def count_available_accuracy(self) -> int:
        """
        Count the number of available accuracy records for the current evaluation config.
        Returns 0 if no records exist for the current evaluation_md5.
        """
        count = 0
        prefix = f"{self._current_evaluation_md5}-"
        for key in self._accuracy_cache.keys():
            if key.startswith(prefix):
                count += 1
        return count


class YamlTuningAccuracyManager(TuningAccuracyManagerInfra):
    """Manager for loading YAML-based tuning accuracy."""
    
    def load_accuracy(self, database: str, evaluation_config: EvaluateServiceConfig) -> TuningAccuracyInfra:
        """
        Load the tuning accuracy from the specified database path.
        Returns an accuracy instance even if no records exist (empty accuracy).
        
        Args:
            database: str, the path to the history database directory
            evaluation_config: EvaluateServiceConfig, the evaluation configuration
            
        Returns:
            TuningAccuracyInfra: The tuning accuracy instance
            
        Raises:
            RuntimeError: If failed to create or load accuracy database
        """
        try:
            return YamlTuningAccuracy(database, evaluation_config)
        except Exception as e:
            error_msg = f"Failed to create or load accuracy database from {database}."
            get_logger().error(error_msg)
            raise RuntimeError(error_msg) from e
