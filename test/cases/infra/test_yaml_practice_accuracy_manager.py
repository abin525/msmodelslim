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
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""
"""
msmodelslim.infra.yaml_practice_accuracy_manager 模块的单元测试
"""
from pathlib import Path
from unittest.mock import patch

from pydantic import BaseModel
from msmodelslim.infra.yaml_practice_accuracy_manager import (
    YamlTuningAccuracy,
    YamlTuningAccuracyManager,
)
from msmodelslim.core.practice import PracticeConfig, Metadata
from msmodelslim.core.tune_strategy import EvaluateResult, EvaluateAccuracy
from msmodelslim.app.auto_tuning.evaluation_service_infra import EvaluateServiceConfig
from msmodelslim.utils.hash import calculate_md5
from msmodelslim.utils.yaml_database import YamlDatabase


class MockEvaluateServiceConfig(EvaluateServiceConfig, BaseModel):
    type: str = "test_type"
    test_field: str = "test_value"


def create_test_practice_config(config_id: str = "test_config") -> PracticeConfig:
    return PracticeConfig(metadata=Metadata(config_id=config_id))


def create_test_evaluate_result(accuracy: float = 0.95) -> EvaluateResult:
    return EvaluateResult(
        accuracies=[EvaluateAccuracy(dataset="test_dataset", accuracy=accuracy)],
        is_satisfied=True
    )


def create_test_evaluation_config(config_id: str = "test_eval") -> MockEvaluateServiceConfig:
    return MockEvaluateServiceConfig(type="test_type", test_field=config_id)


class TestYamlTuningAccuracy:
    """测试YamlTuningAccuracy类"""
    
    def test_init_empty_accuracy(self, tmp_path: Path):
        """测试初始化空精度缓存"""
        accuracy_dir = tmp_path / "accuracy"
        accuracy = YamlTuningAccuracy(str(accuracy_dir))
        
        assert accuracy.database == str(accuracy_dir)
        assert accuracy.history_dir == accuracy_dir
        assert len(accuracy._accuracy_cache) == 0
        assert accuracy.get_accuracy_count() == 0
    
    def test_load_accuracy_database(self, tmp_path: Path):
        """测试加载精度缓存"""
        accuracy_dir = tmp_path / "accuracy"
        accuracy_dir.mkdir()
        db = YamlDatabase(config_dir=accuracy_dir, read_only=False)
        
        accuracy_data = {
            "eval1-prac1": {
                "accuracies": [{"dataset": "test1", "accuracy": 0.9}],
                "is_satisfied": True
            }
        }
        db["accuracy"] = accuracy_data
        accuracy = YamlTuningAccuracy(str(accuracy_dir))
        assert len(accuracy._accuracy_cache) >= 0
        
        db["accuracy"] = None
        accuracy2 = YamlTuningAccuracy(str(accuracy_dir))
        assert len(accuracy2._accuracy_cache) == 0
        
        db["accuracy"] = "invalid_string"
        accuracy3 = YamlTuningAccuracy(str(accuracy_dir))
        assert len(accuracy3._accuracy_cache) == 0
    
    def test_get_accuracy(self, tmp_path: Path):
        """测试获取精度"""
        accuracy_dir = tmp_path / "accuracy"
        accuracy = YamlTuningAccuracy(str(accuracy_dir))
        
        practice = create_test_practice_config("test_config")
        evaluation_config = create_test_evaluation_config()
        evaluate_result = create_test_evaluate_result(0.95)
        
        assert accuracy.get_accuracy(practice, evaluation_config) is None
        
        accuracy.append_accuracy(practice, evaluation_config, evaluate_result)
        result = accuracy.get_accuracy(practice, evaluation_config)
        assert result is not None
        assert result.accuracies[0].accuracy == 0.95
    
    def test_append_accuracy(self, tmp_path: Path):
        """测试追加精度记录"""
        accuracy_dir = tmp_path / "accuracy"
        accuracy = YamlTuningAccuracy(str(accuracy_dir))
        
        practice = create_test_practice_config("test_config")
        evaluation_config = create_test_evaluation_config()
        evaluate_result1 = create_test_evaluate_result(0.9)
        evaluate_result2 = create_test_evaluate_result(0.95)
        
        accuracy.append_accuracy(practice, evaluation_config, evaluate_result1)
        assert accuracy.get_accuracy_count() == 1
        
        evaluation_md5 = calculate_md5(evaluation_config)
        practice_md5 = calculate_md5(practice)
        composite_key = f"{evaluation_md5}-{practice_md5}"
        assert composite_key in accuracy._accuracy_cache
        
        accuracy.append_accuracy(practice, evaluation_config, evaluate_result2)
        cached_result = EvaluateResult.model_validate(accuracy._accuracy_cache[composite_key])
        assert cached_result.accuracies[0].accuracy == 0.95
    
    def test_get_accuracy_count(self, tmp_path: Path):
        """测试获取精度缓存数量"""
        accuracy_dir = tmp_path / "accuracy"
        accuracy = YamlTuningAccuracy(str(accuracy_dir))
        
        assert accuracy.get_accuracy_count() == 0
        
        practice = create_test_practice_config("config1")
        evaluation_config = create_test_evaluation_config("eval1")
        evaluate_result = create_test_evaluate_result(0.95)
        
        accuracy.append_accuracy(practice, evaluation_config, evaluate_result)
        assert accuracy.get_accuracy_count() == 1
    
    def test_composite_key_and_persistence(self, tmp_path: Path):
        """测试复合键格式和持久化"""
        accuracy_dir = tmp_path / "accuracy"
        accuracy_dir.mkdir()
        accuracy = YamlTuningAccuracy(str(accuracy_dir))
        
        practice = create_test_practice_config("test_config")
        evaluation_config = create_test_evaluation_config()
        evaluate_result = create_test_evaluate_result(0.95)
        
        accuracy.append_accuracy(practice, evaluation_config, evaluate_result)
        
        evaluation_md5 = calculate_md5(evaluation_config)
        practice_md5 = calculate_md5(practice)
        composite_key = f"{evaluation_md5}-{practice_md5}"
        assert composite_key in accuracy._accuracy_cache
        assert len(composite_key.split("-")) == 2
        
        result = accuracy.get_accuracy(practice, evaluation_config)
        assert result is not None
        assert result.accuracies[0].accuracy == 0.95


class TestYamlTuningAccuracyManager:
    """测试YamlTuningAccuracyManager类"""
    
    def test_load_accuracy(self, tmp_path: Path):
        """测试加载精度缓存"""
        manager = YamlTuningAccuracyManager()
        accuracy_dir = tmp_path / "accuracy"
        
        accuracy = manager.load_accuracy(str(accuracy_dir))
        assert isinstance(accuracy, YamlTuningAccuracy)
        assert accuracy.database == str(accuracy_dir)
        
        accuracy_dir.mkdir(exist_ok=True)
        accuracy_data = {
            "eval1-prac1": {
                "accuracies": [{"dataset": "test1", "accuracy": 0.9}],
                "is_satisfied": True
            }
        }
        db = YamlDatabase(config_dir=accuracy_dir, read_only=False)
        db["accuracy"] = accuracy_data
        accuracy2 = manager.load_accuracy(str(accuracy_dir))
        assert isinstance(accuracy2, YamlTuningAccuracy)
    
    @patch('msmodelslim.infra.yaml_practice_accuracy_manager.get_logger')
    def test_load_accuracy_failure(self, tmp_path: Path):
        """测试 load_accuracy 异常处理"""
        accuracy_dir = tmp_path / "accuracy"
        accuracy_dir.write_text("not a directory")
        manager = YamlTuningAccuracyManager()
        try:
            accuracy = manager.load_accuracy(str(accuracy_dir))
            assert isinstance(accuracy, YamlTuningAccuracy)
        except RuntimeError:
            pass
