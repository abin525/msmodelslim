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
import re
from typing import List, Optional, Any, Literal

from pydantic import Field, field_validator

from msmodelslim.core.tune_strategy import EvaluateAccuracy
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger

from .base import BasePrecheckRule, BasePrecheckConfig
def _default_basic_garbled_test_cases() -> List[str]:
    """返回默认的基本乱码检测测试用例"""
    return ["How are you?"]


class BasicGarbledPrecheckConfig(BasePrecheckConfig):
    """基本乱码检测预检查配置"""
    type: Literal["basic_garbled"] = "basic_garbled"
    test_cases: List[str] = Field(
        default_factory=_default_basic_garbled_test_cases,
        min_length=1,
        description="List of test cases in string format, English only. Must contain at least one non-empty test case."
    )
    
    @field_validator('test_cases', mode='before')
    @classmethod
    def parse_test_cases(cls, v: Any) -> List[str]:
        """解析测试用例列表"""
        if isinstance(v, list):
            return [str(item) for item in v]
        elif v is not None:
            return [str(v)]
        return v
    
    @field_validator('test_cases', mode='after')
    @classmethod
    def validate_test_cases(cls, v: List[str]) -> List[str]:
        """验证测试用例列表不为空且每个元素都是非空字符串"""
        if not v:
            raise SchemaValidateError(
                "test_cases must contain at least one test case",
                action="Please provide at least one non-empty test case"
            )
        for idx, test_case in enumerate(v):
            if not test_case or not test_case.strip():
                raise SchemaValidateError(
                    f"test_cases[{idx}] must be a non-empty string",
                    action=f"Please provide a non-empty string for test_cases[{idx}]"
                )
        return v


class BasicGarbledRule(BasePrecheckRule):
    """
    基本乱码检测预检查规则。
    
    检测模型输出是否为乱码，适用于基本的乱码情况检测。
    """
    
    def __init__(self, config: BasicGarbledPrecheckConfig):
        """
        初始化基本乱码检测预检查规则。
        
        Args:
            config: 基本乱码检测预检查配置
        """
        super().__init__(config)
        self.config: BasicGarbledPrecheckConfig = config
    
    def is_garbled_text(self, text: str) -> bool:
        """
        判断文本是否为乱码。
        
        乱码的特征：
        1. 大量重复字符（连续相同字符超过总长度的30%）
        2. 包含大量无法识别的字符（非中英文、数字、常见标点）
        3. 包含大量特殊符号或控制字符
        4. 存在明显的重复模式
            
        Args:
            text: 要检查的文本
            
        Returns:
            True 如果是乱码，False 否则
        """
        text = text.strip()
        
        # strip 后如果为空，视为乱码
        if not text:
            get_logger().debug("is_garbled_text: Empty text detected")
            return True
        
        text_len = len(text)
        
        # 检查1: 连续重复字符检测
        max_repeat = 0
        current_char = None
        current_count = 0
        for char in text:
            if char == current_char:
                current_count += 1
                max_repeat = max(max_repeat, current_count)
            else:
                current_char = char
                current_count = 1
        
        # 如果最长连续重复字符超过文本长度的30%，可能是乱码
        if max_repeat > text_len * 0.3:
            get_logger().debug("is_garbled_text: Excessive repeated characters detected")
            return True
        
        # 检查2: 非正常字符比例
        normal_chars = re.findall(r'[\u4e00-\u9fff\w\s，。！？、；：""''（）【】《》.,!?;:()\\[\\]{}"\'-]', text)
        normal_ratio = len(normal_chars) / text_len
        
        # 如果正常字符比例低于50%，可能是乱码
        if normal_ratio < 0.5:
            get_logger().debug("is_garbled_text: Low normal character ratio detected")
            return True
        
        # 检查3: 特殊控制字符或乱码字符，是否包含大量不可打印字符或特殊Unicode字符
        control_chars = sum(1 for c in text if ord(c) < 32 and c not in '\n\r\t')
        if control_chars > text_len * 0.1:
            get_logger().debug("is_garbled_text: Excessive control characters detected")
            return True
        
        # 检查4: 重复模式检测（如 "abcabcabc" 或 "111111"）
        if text_len >= 6:
            max_pattern_len = min(10, text_len // 3)
            for pattern_len in range(2, max_pattern_len):
                # 检查文本开头的模式是否在文本中重复出现
                pattern = text[:pattern_len]
                count = text.count(pattern)
                # 如果模式重复3次以上，且重复部分占总长度的50%以上，可能是乱码
                if count >= 3 and len(pattern) * count >= text_len * 0.5:
                    get_logger().debug("is_garbled_text: Repeated pattern detected")
                    return True
        
        return False
    
    def check(
        self,
        host: str,
        port: int,
        served_model_name: str,
        datasets: List[str]
    ) -> Optional[List[EvaluateAccuracy]]:
        """
        执行乱码检测预检查。
        
        对配置中的所有测试用例进行验证，如果任何一个测试用例失败，则预检查失败。
        
        Args:
            host: 服务器主机地址
            port: 服务器端口
            served_model_name: 模型名称
            datasets: 数据集列表
            
        Returns:
            如果检查失败，返回不达标的结果列表；如果检查通过，返回 None
        """
        if not self.config.test_cases:
            get_logger().warning("No test cases configured for garbled text precheck. Skipping.")
            return None
        
        get_logger().info(f"Testing model with {len(self.config.test_cases)} test case(s) for garbled text detection...")
        
        # 遍历所有测试用例
        for idx, test_message in enumerate(self.config.test_cases, 1):
            try:
                get_logger().debug(f"Running garbled text test case {idx}/{len(self.config.test_cases)}: {test_message}")
                test_response = self.test_chat_via_api(
                    host=host,
                    port=port,
                    served_model_name=served_model_name,
                    test_message=test_message,
                    max_tokens=self.config.max_tokens
                )
                get_logger().debug(f"test_response: {test_response}")
                
                # 检查乱码
                is_garbled = self.is_garbled_text(test_response)
                if is_garbled:
                    get_logger().warning(
                        f"Garbled text test case {idx} failed: Garbled output detected for message '{test_message}'. "
                        "Skipping evaluation stage."
                    )
                    return [
                        EvaluateAccuracy(dataset=dataset, accuracy=0.0)
                        for dataset in datasets
                    ]
                
                get_logger().debug(f"Garbled text test case {idx} passed: No garbled text detected")
                
            except Exception as e:
                get_logger().warning(
                    f"Failed to execute garbled text test case {idx} (message: '{test_message}', error: {e}). "
                    "Proceeding with evaluation."
                )
                # 如果测试用例执行失败，继续执行下一个测试用例
                continue
        
        get_logger().info("All garbled text test cases passed. Proceeding with evaluation.")
        return None
