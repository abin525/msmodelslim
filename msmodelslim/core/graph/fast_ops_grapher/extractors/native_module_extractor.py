"""native_module_extractor.py 定义了 NativeModuleExtractor 类，用于从通用的 PyTorch nn.Module 中提取计算图。"""
from typing import Any, Tuple, Dict

from torch import nn

from msmodelslim.core.graph.fast_ops_grapher.extractors.base_extractor import BaseExtractor


class NativeModuleExtractor(BaseExtractor):
    """NativeModuleExtractor 用于从通用的 PyTorch nn.Module 中提取计算图。"""

    def __init__(self, module: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
        self._module = module
        self._args = args
        self._kwargs = kwargs

    @staticmethod
    def create(module: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> 'NativeModuleExtractor':
        return NativeModuleExtractor(module, args, kwargs)

    @property
    def target_module(self) -> nn.Module:
        return self._module

    @property
    def dummy_inputs(self) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        return (self._args, self._kwargs)
