#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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
from abc import ABC, abstractmethod
from typing import Callable


class AttentionAnalysisInterface(ABC):
    """Attention结构的敏感分析需要在模型适配器中实现的接口方法"""

    @abstractmethod
    def get_attention_module_cls(self) -> str:
        """返回用于匹配注意力层的模块类（即需要挂 hook 的 attention 子模块）的字符串表示。"""
        ...

    @abstractmethod
    def get_attention_output_extractor(self) -> Callable:
        """
        返回一个回调函数，输入为 attention 模块的 forward 输出（例如一个张量的元组），
        回调函数返回敏感层分析需要的张量部分。
        """
        ...
