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
import fnmatch
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List

import torch.nn as nn
from tqdm import tqdm


class AnalysisTargetMatcher(ABC):
    """抽象基类：按模型结构匹配目标层。子类只需实现 _matches(module)，基类统一做 named_modules 遍历。"""

    def get_target_layers(self, model: nn.Module) -> List[str]:
        """遍历 model.named_modules()，收集满足 _matches(module) 的层名（唯一循环）。"""
        return [name for name, module in model.named_modules() if self._matches(module)]

    @staticmethod
    def filter_layers_by_patterns(layer_names: List[str], patterns: List[str]) -> List[str]:
        """按 patterns 过滤层名（支持 fnmatch）。"""
        if not patterns or patterns == ['*']:
            return layer_names
        filtered = []
        for layer_name in layer_names:
            for pattern in patterns:
                if fnmatch.fnmatch(layer_name, pattern):
                    filtered.append(layer_name)
                    break
        return filtered

    @abstractmethod
    def _matches(self, module: nn.Module) -> bool:
        """当前 module 是否算作目标层。"""
        ...


class BaseAnalysisMethod(ABC):
    """Abstract base class for layer analysis methods"""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the analysis method"""
        pass

    @abstractmethod
    def get_hook(self) -> Callable:
        """Get the hook function to collect data during model inference."""
        pass


class UnaryAnalysisMethod(BaseAnalysisMethod):
    """Abstract base class for layer analysis methods"""

    @abstractmethod
    def compute_score(self, layer_data: Dict[str, Any]) -> float:
        """Compute analysis score for a layer given collected data"""
        pass


class BinaryAnalysisMethod(BaseAnalysisMethod):
    """Abstract base class for layer analysis methods"""

    @abstractmethod
    def compute_score(self, layer_data_before: Dict[str, Any], layer_data_after: Dict[str, Any]) -> float:
        """Compute analysis score for a layer given collected data before and after"""
        pass
