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
msmodelslim.infra.evaluation.precheck 模块的单元测试
主要测试模型输出预检功能
"""
from unittest.mock import patch, MagicMock
import pytest

from msmodelslim.infra.evaluation.precheck.prechecker import (
    PrecheckerFactory,
    ModelOutputPrechecker,
    model_output_precheck,
)
from msmodelslim.infra.evaluation.precheck.expected_answer_rule import (
    ExpectedAnswerRule,
    ExpectedAnswerPrecheckConfig,
    TestCase,
    parse_test_case,
)
from msmodelslim.infra.evaluation.precheck.garbled_text_rule import (
    GarbledTextRule,
    GarbledTextPrecheckConfig,
    EmptyTextCheckItem,
    RepeatedCharCheckItem,
    NormalCharRatioCheckItem,
    ControlCharCheckItem,
    RepeatedPatternCheckItem,
    get_all_check_item_names,
)
from msmodelslim.core.tune_strategy import EvaluateAccuracy


class TestPrecheckerFactory:
    """测试PrecheckerFactory类"""
    
    def test_supported_types(self):
        """测试获取和检查支持的类型"""
        types = PrecheckerFactory.get_supported_types()
        assert isinstance(types, list)
        # 验证已知支持的类型
        assert PrecheckerFactory.is_supported_type("expected_answer") is True
        assert PrecheckerFactory.is_supported_type("garbled_text") is True
    
    def test_create_expected_answer_rule(self):
        """测试创建期望答案验证规则"""
        factory = PrecheckerFactory()
        config_dict = {
            "type": "expected_answer",
            "test_cases": [
                # ExpectedAnswerPrecheckConfig 支持 dict(one key-value) 或 str
                {"What is 2+2?": "4"}
            ]
        }
        
        rule = factory.create(config_dict)
        assert isinstance(rule, ExpectedAnswerRule)
        assert len(rule.config.test_cases) == 1
    
    def test_create_garbled_text_rule(self):
        """测试创建乱码检测规则"""
        factory = PrecheckerFactory()
        config_dict = {
            "type": "garbled_text",
            "test_cases": [
                {"message": "How are you?", "items": ["empty_text"]}
            ]
        }
        
        rule = factory.create(config_dict)
        assert isinstance(rule, GarbledTextRule)
        assert len(rule.config.test_cases) == 1


class TestModelOutputPrechecker:
    """测试ModelOutputPrechecker类"""
    
    @pytest.mark.parametrize("configs,expected_count", [
        (None, 0),
        ([{"type": "expected_answer", "test_cases": [{"test": "answer"}]}], 1),
        ([{"type": "invalid_type", "test_cases": []}], 0),
    ])
    def test_init(self, configs, expected_count):
        """测试初始化（空配置、有效配置、无效配置）"""
        prechecker = ModelOutputPrechecker(configs=configs)
        assert len(prechecker.precheckers) == expected_count
    
    def test_check_no_precheckers(self):
        """测试没有预检查器时返回None"""
        prechecker = ModelOutputPrechecker(configs=None)
        result = prechecker.check(
            host="localhost",
            port=8000,
            served_model_name="test_model",
            datasets=["test_dataset"]
        )
        assert result is None
    
    @patch('msmodelslim.infra.evaluation.precheck.prechecker.BasePrecheckRule.test_chat_via_api')
    def test_check_all_passed(self, mock_test_chat):
        """测试所有预检查通过"""
        mock_test_chat.return_value = "The answer is 4"
        
        configs = [
            {
                "type": "expected_answer",
                "test_cases": [{"What is 2+2?": "4"}]
            }
        ]
        prechecker = ModelOutputPrechecker(configs=configs)
        
        result = prechecker.check(
            host="localhost",
            port=8000,
            served_model_name="test_model",
            datasets=["test_dataset"]
        )
        assert result is None
    
    @patch('msmodelslim.infra.evaluation.precheck.prechecker.BasePrecheckRule.test_chat_via_api')
    def test_check_one_failed(self, mock_test_chat):
        """测试一个预检查失败"""
        mock_test_chat.return_value = "I don't know"
        
        configs = [
            {
                "type": "expected_answer",
                "test_cases": [{"What is 2+2?": "4"}]
            }
        ]
        prechecker = ModelOutputPrechecker(configs=configs)
        
        result = prechecker.check(
            host="localhost",
            port=8000,
            served_model_name="test_model",
            datasets=["test_dataset"]
        )
        assert result is not None
        assert len(result) == 1
        assert result[0].dataset == "test_dataset"
        assert result[0].accuracy == 0.0
    
    @patch('msmodelslim.infra.evaluation.precheck.prechecker.BasePrecheckRule.test_chat_via_api')
    def test_check_multiple_precheckers_first_fails(self, mock_test_chat):
        """测试多个预检查器，第一个失败"""
        mock_test_chat.return_value = "I don't know"
        
        configs = [
            {
                "type": "expected_answer",
                "test_cases": [{"What is 2+2?": "4"}]
            },
            {
                "type": "garbled_text",
                "test_cases": [{"message": "How are you?"}]
            }
        ]
        prechecker = ModelOutputPrechecker(configs=configs)
        
        result = prechecker.check(
            host="localhost",
            port=8000,
            served_model_name="test_model",
            datasets=["test_dataset"]
        )
        # 第一个失败，应该立即返回，不执行第二个
        assert result is not None
        assert len(result) == 1


class TestExpectedAnswerRule:
    """测试ExpectedAnswerRule类"""
    
    @pytest.mark.parametrize("text,expected_answer,should_match", [
        ("This is the answer", "answer", True),
        ("This is wrong", "answer", False),
        ("This is answer1", ["answer1", "answer2"], True),
        ("This is answer2", ["answer1", "answer2"], True),
        ("This is wrong", ["answer1", "answer2"], False),
        ("This is the answer", "ANSWER", True),  # 大小写不敏感
        ("This is the ANSWER", "answer", True),  # 大小写不敏感
        ("any response", None, True),  # None值总是匹配
    ])
    def test_contains_expected_answer(self, text, expected_answer, should_match):
        """测试期望答案匹配（字符串、列表、大小写不敏感、None值）"""
        # contains_expected_answer 与 config 无关：用最小合法 config 初始化即可
        rule = ExpectedAnswerRule(ExpectedAnswerPrecheckConfig(test_cases=["test"]))
        assert rule.contains_expected_answer(text, expected_answer) is should_match
    
    @patch('msmodelslim.infra.evaluation.precheck.expected_answer_rule.BasePrecheckRule.test_chat_via_api')
    def test_check_all_passed(self, mock_test_chat):
        """测试所有测试用例通过"""
        # 两个测试用例分别返回匹配的答案
        mock_test_chat.side_effect = ["The answer is 4", "The answer is 6"]
        
        config = ExpectedAnswerPrecheckConfig(
            test_cases=[
                {"What is 2+2?": "4"},
                {"What is 3+3?": "6"},
            ]
        )
        rule = ExpectedAnswerRule(config)
        
        result = rule.check(
            host="localhost",
            port=8000,
            served_model_name="test_model",
            datasets=["test_dataset"]
        )
        assert result is None
        assert mock_test_chat.call_count == 2
    
    @patch('msmodelslim.infra.evaluation.precheck.expected_answer_rule.BasePrecheckRule.test_chat_via_api')
    def test_check_one_failed(self, mock_test_chat):
        """测试一个测试用例失败"""
        call_count = [0]
        def side_effect(*args, **kwargs):
            call_count[0] += 1
            # 第一个调用返回正确答案，第二个调用返回错误答案
            if call_count[0] == 1:
                return "The answer is 4"
            else:
                return "I don't know"
        
        mock_test_chat.side_effect = side_effect
        
        config = ExpectedAnswerPrecheckConfig(
            test_cases=[
                {"What is 2+2?": "4"},
                {"What is 3+3?": "6"},
            ]
        )
        rule = ExpectedAnswerRule(config)
        
        result = rule.check(
            host="localhost",
            port=8000,
            served_model_name="test_model",
            datasets=["test_dataset"]
        )
        assert result is not None
        assert len(result) == 1
        assert result[0].accuracy == 0.0
    
    @patch('msmodelslim.infra.evaluation.precheck.expected_answer_rule.BasePrecheckRule.test_chat_via_api')
    def test_check_no_expected_answer(self, mock_test_chat):
        """测试没有期望答案的测试用例"""
        mock_test_chat.return_value = "Any response"
        
        config = ExpectedAnswerPrecheckConfig(
            test_cases=[
                "What is 2+2?"
            ]
        )
        rule = ExpectedAnswerRule(config)
        
        result = rule.check(
            host="localhost",
            port=8000,
            served_model_name="test_model",
            datasets=["test_dataset"]
        )
        assert result is None
    


class TestGarbledTextRule:
    """测试GarbledTextRule类"""
    
    @patch('msmodelslim.infra.evaluation.precheck.garbled_text_rule.BasePrecheckRule.test_chat_via_api')
    def test_check_all_passed(self, mock_test_chat):
        """测试所有测试用例通过"""
        mock_test_chat.return_value = "This is a normal response."
        
        config = GarbledTextPrecheckConfig(
            test_cases=[
                {"message": "How are you?", "items": ["empty_text"]}
            ]
        )
        rule = GarbledTextRule(config)
        
        result = rule.check(
            host="localhost",
            port=8000,
            served_model_name="test_model",
            datasets=["test_dataset"]
        )
        assert result is None
    
    @patch('msmodelslim.infra.evaluation.precheck.garbled_text_rule.BasePrecheckRule.test_chat_via_api')
    def test_check_garbled_detected(self, mock_test_chat):
        """测试检测到乱码"""
        mock_test_chat.return_value = ""  # 空文本
        
        config = GarbledTextPrecheckConfig(
            test_cases=[
                {"message": "How are you?", "items": ["empty_text"]}
            ]
        )
        rule = GarbledTextRule(config)
        
        result = rule.check(
            host="localhost",
            port=8000,
            served_model_name="test_model",
            datasets=["test_dataset"]
        )
        assert result is not None
        assert len(result) == 1
        assert result[0].accuracy == 0.0
    


class TestGarbledTextCheckItems:
    """测试乱码检测检查项"""
    
    def test_empty_text_check_item(self):
        """测试空文本检查项"""
        item = EmptyTextCheckItem()
        assert item.name == "empty_text"
        assert item.check("") is True
        assert item.check("   ") is True
        assert item.check("valid text") is False
    
    def test_repeated_char_check_item(self):
        """测试重复字符检查项"""
        item = RepeatedCharCheckItem(threshold=0.3)
        assert item.name == "repeated_char"
        
        # 大量重复字符
        assert item.check("a" * 100) is True
        # 正常文本
        assert item.check("This is a normal text.") is False
    
    def test_normal_char_ratio_check_item(self):
        """测试正常字符比例检查项"""
        item = NormalCharRatioCheckItem(min_ratio=0.5)
        assert item.name == "normal_char_ratio"
        
        # 大量非正常字符
        assert item.check("\x00\x01\x02" * 50) is True
        # 正常文本
        assert item.check("This is a normal text with Chinese 中文.") is False
    
    def test_control_char_check_item(self):
        """测试控制字符检查项"""
        item = ControlCharCheckItem(max_ratio=0.1)
        assert item.name == "control_char"
        
        # 大量控制字符
        assert item.check("\x00\x01\x02" * 50) is True
        # 正常文本（包含换行和制表符）
        assert item.check("Normal text\nwith newline\tand tab.") is False
    
    def test_repeated_pattern_check_item(self):
        """测试重复模式检查项"""
        item = RepeatedPatternCheckItem(min_pattern_count=3, min_pattern_ratio=0.5)
        assert item.name == "repeated_pattern"
        
        # 重复模式
        assert item.check("abc" * 20) is True
        # 正常文本
        assert item.check("This is a normal text without patterns.") is False
        # 太短的文本
        assert item.check("ab") is False
    
    def test_get_all_check_item_names(self):
        """测试获取所有检查项名称"""
        names = get_all_check_item_names()
        assert isinstance(names, list)
        assert "empty_text" in names
        assert "repeated_char" in names
        assert "normal_char_ratio" in names
        assert "control_char" in names
        assert "repeated_pattern" in names


class TestModelOutputPrecheckDecorator:
    """测试model_output_precheck装饰器"""
    
    @pytest.mark.parametrize("eval_config_attr,precheck_value,server_info", [
        (None, None, {}),  # 没有eval_config
        ("eval_config", None, {}),  # 没有precheck配置
        ("eval_config", "not a list", {}),  # precheck不是列表
        ("eval_config", [], {}),  # precheck为空列表
        ("eval_config", [{"type": "expected_answer"}], {"host": None, "port": None, "served_model_name": None}),  # 缺少服务器信息
    ])
    def test_decorator_skip_precheck(self, eval_config_attr, precheck_value, server_info):
        """测试各种跳过预检查的场景"""
        @model_output_precheck
        def test_func(self):
            return "original_result"
        
        class TestClass:
            def __init__(self):
                if eval_config_attr:
                    self.eval_config = MagicMock()
                    self.eval_config.precheck = precheck_value
                    for key, value in server_info.items():
                        setattr(self.eval_config, key, value)
        
        obj = TestClass()
        result = test_func(obj)
        assert result == "original_result"
    
    @patch('msmodelslim.infra.evaluation.precheck.prechecker.ModelOutputPrechecker')
    def test_decorator_precheck_passed(self, mock_prechecker_class):
        """测试预检查通过时执行原函数"""
        mock_prechecker = MagicMock()
        mock_prechecker.check.return_value = None  # 预检查通过
        mock_prechecker_class.return_value = mock_prechecker
        
        @model_output_precheck
        def test_func(self):
            return "original_result"
        
        class TestClass:
            def __init__(self):
                self.eval_config = MagicMock()
                self.eval_config.precheck = [{"type": "expected_answer"}]
                self.eval_config.host = "localhost"
                self.eval_config.port = 8000
                self.eval_config.served_model_name = "test_model"
                self.datasets = ["test_dataset"]
        
        obj = TestClass()
        result = test_func(obj)
        assert result == "original_result"
        mock_prechecker.check.assert_called_once()
    
    @patch('msmodelslim.infra.evaluation.precheck.prechecker.ModelOutputPrechecker')
    def test_decorator_precheck_failed(self, mock_prechecker_class):
        """测试预检查失败时返回失败结果"""
        mock_prechecker = MagicMock()
        mock_prechecker.check.return_value = [EvaluateAccuracy(dataset="test_dataset", accuracy=0.0)]
        mock_prechecker_class.return_value = mock_prechecker
        
        @model_output_precheck
        def test_func(self):
            return "original_result"
        
        class TestClass:
            def __init__(self):
                self.eval_config = MagicMock()
                self.eval_config.precheck = [{"type": "expected_answer"}]
                self.eval_config.host = "localhost"
                self.eval_config.port = 8000
                self.eval_config.served_model_name = "test_model"
                self.datasets = ["test_dataset"]
        
        obj = TestClass()
        result = test_func(obj)
        assert result is not None
        assert len(result) == 1
        assert result[0].accuracy == 0.0
        # 原函数不应该被执行
        mock_prechecker.check.assert_called_once()


class TestParseTestCase:
    """测试解析测试用例函数"""
    
    @pytest.mark.parametrize("input_data,expected_message,expected_answer", [
        ({"What is 2+2?": "4"}, "What is 2+2?", "4"),
        ({"test": ""}, "test", None),  # 空字符串转为None
        ({"test": []}, "test", None),  # 空列表转为None
        ("What is 2+2?", "What is 2+2?", None),  # 字符串格式
    ])
    def test_parse_test_case_valid(self, input_data, expected_message, expected_answer):
        """测试解析有效格式的测试用例"""
        test_case = parse_test_case(input_data)
        assert isinstance(test_case, TestCase)
        assert test_case.message == expected_message
        assert test_case.expected_answer == expected_answer
    
    @pytest.mark.parametrize("invalid_input", [
        123,  # 不是字典也不是字符串
        {"message": "test", "answer": "test", "other": "value"},  # 多键值对
    ])
    def test_parse_test_case_invalid(self, invalid_input):
        """测试解析无效格式的测试用例"""
        with pytest.raises(ValueError):
            parse_test_case(invalid_input)
