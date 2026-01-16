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
from functools import wraps
from typing import List, Optional, Union, Callable, Any

from pydantic import BaseModel, Field, field_validator, model_validator

from msmodelslim.core.tune_strategy import EvaluateAccuracy
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import build_safe_url, safe_post


class TestCase(BaseModel):
    """预检查测试用例"""
    message: str = Field(description="测试消息")
    expected_answer: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="期望在响应中得到的答案应该包含的内容，可以是字符串或字符串列表。如果设置为 None、空字符串或空列表，则仅检查乱码，不验证答案内容"
    )


def parse_test_case(value: Any) -> TestCase:
    """解析测试用例，仅支持字典格式（键值对）"""
    if isinstance(value, dict):
        if len(value) == 1:
            # 字典格式：{"question": "answer"}
            message, expected_answer = next(iter(value.items()))
            # 如果值为空字符串或空列表，表示仅检查乱码，不验证答案
            if expected_answer == "" or expected_answer == []:
                expected_answer = None
            return TestCase(message=message, expected_answer=expected_answer)
        else:
            raise ValueError(f"无效的测试用例格式：{value}。字典格式必须包含且仅包含一个键值对，键为问题，值为答案")
    else:
        raise ValueError(f"无效的测试用例类型：{type(value)}。仅支持字典格式（键值对），例如：{{\"What is 7+8?\": [\"15\", \"fifteen\"]}}")


class PrecheckConfig(BaseModel):
    """乱码检测预检查配置"""
    enabled: bool = Field(default=False, description="是否启用乱码检测")
    test_cases: List[TestCase] = Field(
        default_factory=lambda: [TestCase(message="What is 7+8?", expected_answer=["15", "fifteen"])],
        description="预检查测试用例列表。每个测试用例使用字典格式（键值对），键为问题，值为答案"
    )
    max_tokens: int = Field(default=200, description="最大生成 token 数")
    
    @field_validator('test_cases', mode='before')
    @classmethod
    def parse_test_cases(cls, v: Any) -> List[TestCase]:
        """解析测试用例列表"""
        if v is None:
            return [TestCase(message="What is 7+8?", expected_answer=["15", "fifteen"])]
        
        if isinstance(v, list):
            # 如果传入空列表，返回默认用例
            if len(v) == 0:
                return [TestCase(message="What is 7+8?", expected_answer=["15", "fifteen"])]
            return [parse_test_case(item) for item in v]
        else:
            # 单个测试用例，转换为列表
            return [parse_test_case(v)]


class ModelOutputPrechecker:
    """
    模型输出预检查器。
    
    统一管理乱码检测、答案验证等功能。
    """
    
    def __init__(self, config: Optional[PrecheckConfig] = None):
        """
        初始化预检查器。
        
        Args:
            config: 预检查配置，如果为 None 则使用默认配置
        """
        self.config = config or PrecheckConfig()
    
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
    
    def contains_expected_answer(
        self,
        response: str,
        expected_answer: Optional[Union[str, List[str]]] = None
    ) -> bool:
        """
        检查回答中是否包含期待的内容。
        
        Args:
            response: 模型的回答文本
            expected_answer: 期待回答中需要包含的内容，如果为 None 则使用配置中的值
            
        Returns:
            True 如果回答中包含期待的内容，False 否则
        """
        expected = expected_answer or self.config.expected_answer
        if expected is None:
            return True
        
        expected_list = [expected] if isinstance(expected, str) else expected
        response_lower = response.lower()
        return any(
            exp.lower() in response_lower
            for exp in expected_list
        )
    
    def test_chat_via_api(
        self,
        host: str,
        port: int,
        served_model_name: str,
        test_message: str,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        通过 HTTP API 发送测试消息。
        
        Args:
            host: 服务器主机地址
            port: 服务器端口
            served_model_name: 模型名称
            test_message: 测试消息
            max_tokens: 最大生成 token 数，如果为 None 则使用配置中的值
            
        Returns:
            模型的响应文本
            
        Raises:
            Exception: 如果请求失败
        """
        chat_url = build_safe_url(
            host=host,
            port=port,
            endpoint="/v1/chat/completions",
            scheme='http'
        )
        
        if test_message is None:
            raise ValueError("test_message must be provided")
        
        payload = {
            "model": served_model_name,
            "messages": [
                {"role": "user", "content": test_message}
            ],
            "max_tokens": max_tokens or self.config.max_tokens,
            "temperature": 0.1,
            "extra_body": {
                "chat_template_kwargs": {
                    "thinking": False,
                }
            }
        }
        
        response = safe_post(
            url=chat_url,
            json=payload,
            timeout=30.0
        )
        response.raise_for_status()
        result = response.json()
        
        # 提取响应内容
        if "choices" in result and len(result["choices"]) > 0:
            message = result["choices"][0].get("message", {})
            content = message.get("content", "")
            return content
        else:
            raise ValueError("Invalid response format from chat API")
    
    def check(
        self,
        host: str,
        port: int,
        served_model_name: str,
        datasets: List[str]
    ) -> Optional[List[EvaluateAccuracy]]:
        """
        执行预检查。
        
        对配置中的所有测试用例进行验证，如果任何一个测试用例失败，则预检查失败。
        
        Args:
            host: 服务器主机地址
            port: 服务器端口
            served_model_name: 模型名称
            datasets: 数据集列表
            
        Returns:
            如果检查失败，返回不达标的结果列表；如果检查通过，返回 None
        """
        if not self.config.enabled:
            return None
        
        get_logger().info(f"Testing model with {len(self.config.test_cases)} test case(s) to check for garbled output...")
        
        # 遍历所有测试用例
        for idx, test_case in enumerate(self.config.test_cases, 1):
            try:
                get_logger().debug(f"Running test case {idx}/{len(self.config.test_cases)}: {test_case.message}")
                test_response = self.test_chat_via_api(
                    host=host,
                    port=port,
                    served_model_name=served_model_name,
                    test_message=test_case.message,
                    max_tokens=self.config.max_tokens
                )
                get_logger().debug(f"test_response: {test_response}")
                
                # 检查乱码
                is_garbled = self.is_garbled_text(test_response)
                if is_garbled:
                    get_logger().warning(
                        f"Test case {idx} failed: Garbled output detected for message '{test_case.message}'. "
                        "Skipping evaluation stage."
                    )
                    return [
                        EvaluateAccuracy(dataset=dataset, accuracy=0.0)
                        for dataset in datasets
                    ]
                
                # 如果设置了期望答案，检查答案是否正确
                if test_case.expected_answer is not None:
                    has_expected_answer = self.contains_expected_answer(
                        test_response,
                        test_case.expected_answer
                    )
                    if not has_expected_answer:
                        get_logger().warning(
                            f"Test case {idx} failed: Expected answer not found in response for message '{test_case.message}'. "
                            f"Expected: {test_case.expected_answer}. Skipping evaluation stage."
                        )
                        return [
                            EvaluateAccuracy(dataset=dataset, accuracy=0.0)
                            for dataset in datasets
                        ]
                    get_logger().debug(f"Test case {idx} passed: Expected answer found in response")
                else:
                    get_logger().debug(f"Test case {idx} passed: No garbled text detected (expected_answer not set)")
                
            except Exception as e:
                get_logger().warning(
                    f"Failed to test case {idx} (message: '{test_case.message}', error: {e}). "
                    "Proceeding with evaluation."
                )
                # 如果测试用例执行失败，继续执行下一个测试用例
                continue
        
        get_logger().info("All test cases passed. Model basic chat validation passed. Proceeding with evaluation.")
        return None


def garbled_text_precheck_decorator(enabled: Optional[bool] = None):
    """
    乱码检测装饰器。
    
    如果配置中启用了乱码检测，则在执行测评前进行检测。
    如果检测到乱码或回答不符合预期，则跳过测评并返回不达标的结果。
    
    装饰器会从被装饰方法的实例（self）中获取以下属性：
    - self.eval_config.precheck: 预检查配置
    - self.eval_config.host: 服务器主机地址（用于 API 调用）
    - self.eval_config.port: 服务器端口（用于 API 调用）
    - self.eval_config.served_model_name: 模型名称（用于 API 调用）
    - self.datasets: 数据集列表（用于构建返回结果）
    
    参数：
        enabled: 装饰器级别的开关（可选）
            - None: 使用运行时配置（eval_config.precheck.enabled），推荐方式
            - True: 强制启用（即使配置中禁用）
            - False: 强制禁用（即使配置中启用）
    
    优先级（从高到低）：
    1. 装饰器参数 enabled
    2. 配置中的 eval_config.precheck.enabled
    
    使用示例：
        # 方式1：使用运行时配置（推荐，从 YAML 读取）
        @garbled_text_precheck_decorator()
        def run(self):
            ...
        
        # 方式2：强制启用（代码层面控制）
        @garbled_text_precheck_decorator(enabled=True)
        def run(self):
            ...
        
        # 方式3：强制禁用（代码层面控制）
        @garbled_text_precheck_decorator(enabled=False)
        def run(self):
            ...
    
    Returns:
        装饰后的函数
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(self, *args, **kwargs) -> Any:
            # 优先级1：检查装饰器参数
            if enabled is False:
                get_logger().debug("Precheck disabled by decorator parameter")
                return func(self, *args, **kwargs)
            
            # 从实例中获取配置
            eval_config = getattr(self, 'eval_config', None)
            if not eval_config:
                return func(self, *args, **kwargs)
            
            precheck_config = getattr(eval_config, 'precheck', None)
            
            # 优先级3：检查运行时配置（如果装饰器参数未设置）
            if enabled is None:
                if not precheck_config or not precheck_config.enabled:
                    return func(self, *args, **kwargs)
            # 如果装饰器参数为 True，强制启用，跳过配置检查
            
            # 从配置中获取服务器信息
            host = getattr(eval_config, 'host', None)
            port = getattr(eval_config, 'port', None)
            served_model_name = getattr(eval_config, 'served_model_name', None)
            
            # 如果缺少必要的服务器信息，跳过预检查
            if not all([host, port, served_model_name]):
                get_logger().warning(
                    "Precheck enabled but missing server info (host, port, or served_model_name). "
                    "Skipping precheck."
                )
                return func(self, *args, **kwargs)
            
            # 获取数据集列表（用于构建返回结果）
            datasets = getattr(self, 'datasets', [])
            
            # 使用类执行预检查
            prechecker = ModelOutputPrechecker(config=precheck_config)
            result = prechecker.check(
                host=host,
                port=port,
                served_model_name=served_model_name,
                datasets=datasets
            )
            
            if result is not None:
                return result
            
            return func(self, *args, **kwargs)
        
        return wrapper
    return decorator
