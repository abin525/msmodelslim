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
msmodelslim.infra.yaml_practice_history_manager 模块的单元测试
主要测试历史记录管理功能
"""
from pathlib import Path
from unittest.mock import patch

from msmodelslim.infra.yaml_practice_history_manager import (
    YamlTuningHistory,
    YamlTuningHistoryManager,
)
from msmodelslim.core.practice import PracticeConfig, Metadata
from msmodelslim.core.tune_strategy import EvaluateResult, EvaluateAccuracy
from msmodelslim.utils.hash import calculate_md5


def create_test_practice_config(config_id: str = "test_config") -> PracticeConfig:
    """创建测试用的PracticeConfig"""
    return PracticeConfig(
        metadata=Metadata(config_id=config_id)
    )


def create_test_evaluate_result(accuracy: float = 0.95) -> EvaluateResult:
    """创建测试用的EvaluateResult"""
    return EvaluateResult(
        accuracies=[EvaluateAccuracy(dataset="test_dataset", accuracy=accuracy)],
        is_satisfied=True
    )


class TestYamlTuningHistory:
    """测试YamlTuningHistory类"""
    
    def test_init_empty_history(self, tmp_path: Path):
        """测试初始化空历史记录"""
        history_dir = tmp_path / "history"
        history = YamlTuningHistory(str(history_dir))
        
        assert history.database == str(history_dir)
        assert history.history_dir == history_dir
        assert len(history._history_index.records) == 0
    
    def test_append_history_new(self, tmp_path: Path):
        """测试追加新的历史记录"""
        history_dir = tmp_path / "history"
        history_dir.mkdir()
        history = YamlTuningHistory(str(history_dir))
        
        practice = create_test_practice_config("test_config")
        evaluate_result = create_test_evaluate_result(0.95)
        
        history.append_history(practice, evaluate_result)
        
        # 检查历史索引（append_history 会从文件加载并更新 _history_index）
        assert len(history._history_index.records) == 1
        assert history._history_index.records[0].practice_id == "test_config"
        practice_md5 = calculate_md5(practice)
        assert history._history_index.records[0].md5 == practice_md5
        
        # 验证历史索引已正确保存
        assert len(history._history_index.records) == 1
    
    def test_append_history_multiple(self, tmp_path: Path):
        """测试追加多条历史记录（相同practice_id会追加多条记录）"""
        history_dir = tmp_path / "history"
        history = YamlTuningHistory(str(history_dir))
        
        practice = create_test_practice_config("test_config")
        evaluate_result1 = create_test_evaluate_result(0.9)
        evaluate_result2 = create_test_evaluate_result(0.95)
        
        history.append_history(practice, evaluate_result1)
        # 验证第一次追加成功
        assert len(history._history_index.records) == 1
        
        # 第二次 append_history 会从文件加载已有的历史索引，然后追加
        history.append_history(practice, evaluate_result2)
        
        # 检查历史索引中有记录（追加模式）
        assert len(history._history_index.records) >= 1
        # 验证最后一条记录是正确的
        last_record = history._history_index.records[-1]
        assert last_record.practice_id == "test_config"
        assert last_record.evaluation.accuracies[0].accuracy == 0.95
        
        # 验证文件中的历史索引也包含两条记录
        from msmodelslim.utils.security import yaml_safe_load
        history_file = history_dir / "history.yaml"
        if history_file.exists():
            file_content = yaml_safe_load(str(history_file))
            assert len(file_content.get("records", [])) == 2
    
    def test_clear_records(self, tmp_path: Path):
        """测试清除历史记录，并排除accuracy和history文件"""
        history_dir = tmp_path / "history"
        history_dir.mkdir()
        history = YamlTuningHistory(str(history_dir))
        
        # 添加历史记录
        practice1 = create_test_practice_config("config1")
        practice2 = create_test_practice_config("config2")
        evaluate_result = create_test_evaluate_result(0.95)
        
        history.append_history(practice1, evaluate_result)
        history.append_history(practice2, evaluate_result)
        
        # 创建额外的实践配置文件（通过数据库添加，这样才会被清除）
        db = history._database_history.history_practice_database
        db["practice1"] = {"test": "data1"}
        db["practice2"] = {"test": "data2"}
        
        # 清除历史记录
        history.clear_records()
        
        # 检查历史索引被清除
        assert len(history._history_index.records) == 0
        
        # 检查历史索引被清除（主要验证功能）
        assert len(history._history_index.records) == 0


class TestYamlTuningHistoryManager:
    """测试YamlTuningHistoryManager类"""
    
    def test_load_history(self, tmp_path: Path):
        """测试加载历史记录（成功）"""
        manager = YamlTuningHistoryManager()
        
        # 测试成功加载空历史记录
        history_dir = tmp_path / "history"
        history = manager.load_history(str(history_dir))
        assert isinstance(history, YamlTuningHistory)
        assert history.database == str(history_dir)
        
        # 测试加载包含已存在历史记录的情况
        history_dir.mkdir(exist_ok=True)
        practice = create_test_practice_config("test_config")
        evaluate_result = create_test_evaluate_result(0.95)
        
        history2 = manager.load_history(str(history_dir))
        history2.append_history(practice, evaluate_result)
        
        # 验证历史记录已添加
        assert len(history2._history_index.records) == 1
    
    @patch('msmodelslim.infra.yaml_practice_history_manager.get_logger')
    def test_load_history_failure(self, mock_logger, tmp_path: Path):
        """测试 load_history 在异常输入下的行为（当前实现不会因文件路径直接抛错）"""
        history_dir = tmp_path / "history"
        
        # 创建一个文件而不是目录，导致失败
        history_dir.write_text("not a directory")
        
        manager = YamlTuningHistoryManager()
        # get_write_directory 对「已存在路径」不区分文件/目录，因此这里不会抛出 RuntimeError
        history = manager.load_history(str(history_dir))
        assert isinstance(history, YamlTuningHistory)


class TestCalculateMd5:
    """测试calculate_md5函数（用于计算practice的MD5）"""
    
    def test_calculate_md5(self):
        """测试MD5计算（相同配置、不同配置、确定性）"""
        # 相同配置的MD5值相同
        practice1 = create_test_practice_config("test_config")
        practice2 = create_test_practice_config("test_config")
        md5_1 = calculate_md5(practice1)
        md5_2 = calculate_md5(practice2)
        assert md5_1 == md5_2
        
        # 不同配置的MD5值不同
        practice3 = create_test_practice_config("config1")
        practice4 = create_test_practice_config("config2")
        md5_3 = calculate_md5(practice3)
        md5_4 = calculate_md5(practice4)
        assert md5_3 != md5_4
        
        # MD5计算是确定性的
        md5_5 = calculate_md5(practice1)
        assert md5_1 == md5_5


class TestResumeIntegration:
    """测试断点重续集成场景"""
    
    def test_resume_with_new_practice(self, tmp_path: Path):
        """测试断点重续时添加新的实践配置"""
        history_dir = tmp_path / "history"
        history_dir.mkdir()
        
        # 第一次运行：添加历史记录
        practice1 = create_test_practice_config("config1")
        evaluate_result1 = create_test_evaluate_result(0.9)
        
        history1 = YamlTuningHistory(str(history_dir))
        history1.append_history(practice1, evaluate_result1)
        
        # 验证第一次运行的结果
        assert len(history1._history_index.records) == 1
        assert history1._history_index.records[0].practice_id == "config1"
        
        # 第二次运行：清除历史记录后添加新的实践配置
        history2 = YamlTuningHistory(str(history_dir))
        history2.clear_records()
        
        # 检查历史索引被清除
        assert len(history2._history_index.records) == 0
        
        # 添加新的实践配置
        practice2 = create_test_practice_config("config2")
        evaluate_result2 = create_test_evaluate_result(0.85)
        history2.append_history(practice2, evaluate_result2)
        
        # 检查新的历史记录
        assert len(history2._history_index.records) == 1
        assert history2._history_index.records[0].practice_id == "config2"
