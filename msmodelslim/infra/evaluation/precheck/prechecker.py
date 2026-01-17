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
from functools import wraps
from typing import List, Optional, Dict, Any, Callable

from msmodelslim.core.tune_strategy import EvaluateAccuracy
from msmodelslim.utils.logging import get_logger

from .base import BasePrecheckRule
from .basic_garbled_rule import BasicGarbledRule, BasicGarbledPrecheckConfig
from .expected_answer_rule import ExpectedAnswerRule, ExpectedAnswerPrecheckConfig


class PrecheckerFactory:
    """预检查规则工厂类，根据配置类型创建对应的预检查规则实例"""
    
    # 预检查类型到配置类和规则类的映射
    _TYPE_MAPPING = {
        'basic_garbled': (BasicGarbledPrecheckConfig, BasicGarbledRule),
        'expected_answer': (ExpectedAnswerPrecheckConfig, ExpectedAnswerRule),
    }
    
    @classmethod
    def get_supported_types(cls) -> List[str]:
        """获取支持的所有预检查类型"""
        return list(cls._TYPE_MAPPING.keys())
    
    @classmethod
    def is_supported_type(cls, precheck_type: str) -> bool:
        """检查预检查类型是否支持"""
        return precheck_type in cls._TYPE_MAPPING
    
    @staticmethod
    def create(config_dict: Dict[str, Any]) -> BasePrecheckRule:
        """
        根据配置字典创建预检查规则实例。
        
        Args:
            config_dict: 配置字典，必须包含 'type' 字段
            
        Returns:
            预检查规则实例
            
        Raises:
            ValueError: 如果类型不支持或配置无效
        """
        precheck_type = config_dict.get('type')
        if not precheck_type:
            raise ValueError("Precheck config must have 'type' field")
        
        if not PrecheckerFactory.is_supported_type(precheck_type):
            supported_types = ', '.join(PrecheckerFactory.get_supported_types())
            raise ValueError(
                f"Unsupported precheck type: {precheck_type}. "
                f"Supported types: {supported_types}"
            )
        
        config_class, rule_class = PrecheckerFactory._TYPE_MAPPING[precheck_type]
        config = config_class(**config_dict)
        return rule_class(config)


class ModelOutputPrechecker:
    """
    模型输出预检查器管理器。
    
    统一管理多个预检查器，支持多种预检类型。
    """
    
    def __init__(self, configs: Optional[List[Dict[str, Any]]] = None):
        """
        初始化预检查器管理器。
        
        Args:
            configs: 预检查配置列表，每个配置是一个字典，包含 'type' 字段
        """
        self.precheckers: List[BasePrecheckRule] = []
        if configs:
            for config_dict in configs:
                try:
                    prechecker = PrecheckerFactory.create(config_dict)
                    self.precheckers.append(prechecker)
                except Exception as e:
                    get_logger().warning(f"Failed to create prechecker from config {config_dict}: {e}. Skipping.")
    
    def check(
        self,
        host: str,
        port: int,
        served_model_name: str,
        datasets: List[str]
    ) -> Optional[List[EvaluateAccuracy]]:
        """
        执行所有预检查。
        
        依次执行所有配置的预检查器，如果任何一个预检查失败，则返回失败结果。
        
        Args:
            host: 服务器主机地址
            port: 服务器端口
            served_model_name: 模型名称
            datasets: 数据集列表
            
        Returns:
            如果检查失败，返回不达标的结果列表；如果检查通过，返回 None
        """
        if not self.precheckers:
            get_logger().debug("No precheckers configured. Skipping precheck.")
            return None
        
        get_logger().info(f"Running {len(self.precheckers)} prechecker(s)...")
        
        for idx, prechecker in enumerate(self.precheckers, 1):
            get_logger().debug(f"Running prechecker {idx}/{len(self.precheckers)}: {type(prechecker).__name__}")
            result = prechecker.check(
                host=host,
                port=port,
                served_model_name=served_model_name,
                datasets=datasets
            )
            if result is not None:
                get_logger().warning(f"Prechecker {idx} failed. Skipping evaluation stage.")
                return result
        
        get_logger().info("All precheckers passed. Proceeding with evaluation.")
        return None


def model_output_precheck(func: Callable) -> Callable:
    """
    模型输出预检查装饰器。
    
    如果配置中启用了预检查，则在执行测评前进行检测。
    如果检测到乱码或回答不符合预期，则跳过测评并返回不达标的结果。
    
    装饰器会从被装饰方法的实例（self）中获取以下属性：
    - self.eval_config.precheck: 预检查配置（列表格式）
    - self.eval_config.host: 服务器主机地址（用于 API 调用）
    - self.eval_config.port: 服务器端口（用于 API 调用）
    - self.eval_config.served_model_name: 模型名称（用于 API 调用）
    - self.datasets: 数据集列表（用于构建返回结果）
    
    使用示例：
        @model_output_precheck
        def run(self):
            ...
    
    Returns:
        装饰后的函数
    """
    @wraps(func)
    def wrapper(self, *args, **kwargs) -> Any:
        # 从实例中获取配置
        eval_config = getattr(self, 'eval_config', None)
        if not eval_config:
            return func(self, *args, **kwargs)
        
        precheck_config = getattr(eval_config, 'precheck', None)
        
        # 检查是否配置了预检查
        if precheck_config is None:
            return func(self, *args, **kwargs)
        
        # 只支持列表格式
        if not isinstance(precheck_config, list):
            get_logger().warning(
                f"Precheck config must be a list format, got {type(precheck_config)}. "
                "Skipping precheck."
            )
            return func(self, *args, **kwargs)
        
        # 如果列表为空，跳过预检查
        if not precheck_config:
            return func(self, *args, **kwargs)
        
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
        
        # 使用 ModelOutputPrechecker 执行预检查
        prechecker = ModelOutputPrechecker(configs=precheck_config)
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
