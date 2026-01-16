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
import datetime
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, ConfigDict

from msmodelslim.app.auto_tuning import TuningHistoryManagerInfra, TuningHistory
from msmodelslim.core.practice import PracticeConfig
from msmodelslim.core.tune_strategy import EvaluateResult
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import yaml_safe_load, yaml_safe_dump
from msmodelslim.utils.yaml_database import YamlDatabase


class YamlDatabaseHistory(BaseModel):
    history_practice_database: YamlDatabase
    history_index_file_path: Path

    model_config = ConfigDict(arbitrary_types_allowed=True)


class TuningHistoryIndexUnit(BaseModel):
    practice_id: str
    evaluation: EvaluateResult
    time: str = Field(default_factory=lambda: str(datetime.datetime.now()))


class TuningHistoryIndex(BaseModel):
    records: List[TuningHistoryIndexUnit] = Field(default_factory=list)


class YamlTuningHistoryManager(TuningHistoryManagerInfra):
    def __init__(self):
        self.database_histories: Dict[str, YamlDatabaseHistory] = {}

    def load_history_index(self, database: str) -> Optional[TuningHistoryIndex]:
        """
        Load history index from history.yaml file.
        This is a common method to avoid code duplication.
        
        Args:
            database: str, the path to the history database directory
            
        Returns:
            Optional[TuningHistoryIndex]: The history index if file exists, None otherwise
        """
        history_dir = Path(database)
        history_index_file_path = history_dir / 'history.yaml'
        
        if not history_index_file_path.exists():
            return None
        
        history_content = yaml_safe_load(str(history_index_file_path))
        return TuningHistoryIndex.model_validate(history_content)

    def append_history(self, database: str, history: TuningHistory) -> None:
        if database not in self.database_histories:
            history_dir = Path(database)
            self.database_histories[database] = YamlDatabaseHistory(
                history_practice_database=YamlDatabase(
                    config_dir=history_dir,
                    read_only=False,
                ),
                history_index_file_path=history_dir / 'history.yaml',
            )

        database_history = self.database_histories[database]
        with _get_modifiable_history_index(database_history.history_index_file_path) as history_index:
            history_index.records.append(TuningHistoryIndexUnit(
                practice_id=history.practice.metadata.config_id,
                evaluation=history.evaluation,
            ))
        database_history.history_practice_database[history.practice.metadata.config_id] = history.practice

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
        # Load history index
        history_index = self.load_history_index(database)
        
        if history_index is None:
            return None
        
        history_dir = Path(database)
        
        # Check if index is valid
        if hist_idx < 0 or hist_idx >= len(history_index.records):
            get_logger().info("History record at index %d does not exist. Total records: %d", 
                               hist_idx, len(history_index.records))
            return None
        
        # Get the record at the specified index
        target_record = history_index.records[hist_idx]
        practice_id = target_record.practice_id
        
        # Load practice database
        practice_database = YamlDatabase(
            config_dir=history_dir,
            read_only=True,
        )
        
        if practice_id not in practice_database:
            get_logger().warning("Practice file %s.yaml not found for index %d", practice_id, hist_idx)
            return None
        
        # Load practice config from YAML file
        practice_dict = practice_database[practice_id]
        practice = PracticeConfig.model_validate(practice_dict)
        
        return TuningHistory(
            practice=practice,
            evaluation=target_record.evaluation,
        )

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
        history_dir = Path(database)
        history_index_file_path = history_dir / 'history.yaml'
        
        # Load current history index
        history_index = self.load_history_index(database)
        
        if history_index is None:
            get_logger().warning("History index file does not exist: %s", history_index_file_path)
            return
        
        if not history_index.records:
            get_logger().info("No history records to clear")
            return
        
        if hist_idx < 0 or hist_idx >= len(history_index.records):
            get_logger().warning("Invalid hist_idx %d, total records: %d. No records cleared.", 
                               hist_idx, len(history_index.records))
            return
        
        # Get practice IDs to delete
        records_to_delete = history_index.records[hist_idx:]
        practice_ids_to_delete = [record.practice_id for record in records_to_delete]
        
        get_logger().info("Clearing %d history records starting from index %d (practice_ids: %s)", 
                         len(records_to_delete), hist_idx, practice_ids_to_delete)
        
        # Delete practice YAML files
        for practice_id in practice_ids_to_delete:
            practice_file = history_dir / f"{practice_id}.yaml"
            if practice_file.exists():
                try:
                    practice_file.unlink()
                    get_logger().info("Deleted practice file: %s", practice_file)
                except Exception as e:
                    get_logger().warning("Failed to delete practice file %s: %s", practice_file, e)
            else:
                get_logger().warning("Practice file not found: %s", practice_file)
        
        # Truncate records list in history index
        history_index.records = history_index.records[:hist_idx]
        yaml_safe_dump(history_index.model_dump(), str(history_index_file_path))
        
        get_logger().info("Cleared history records from index %d onwards. Remaining records: %d", 
                         hist_idx, len(history_index.records))


@contextmanager
def _get_modifiable_history_index(history_index_file_path: Path):
    """
    作为上下文管理器，负责：
    1. 从索引文件中加载 PracticeHistoryIndex
    2. 将修改后的 PracticeHistoryIndex 回写到索引文件
    """
    if history_index_file_path.exists():
        history_content = yaml_safe_load(str(history_index_file_path))
        history_index = TuningHistoryIndex.model_validate(history_content)
    else:
        history_index = TuningHistoryIndex()
    try:
        yield history_index
    finally:
        yaml_safe_dump(history_index.model_dump(), str(history_index_file_path))
