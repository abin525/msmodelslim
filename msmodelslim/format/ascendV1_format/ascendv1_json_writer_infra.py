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
from __future__ import annotations

from abc import ABC, abstractmethod


class AscendV1JsonWriterInfra(ABC):
    """AscendV1 量化格式导出时，约束 ``JsonWriter`` 与 safetensors 写入器的创建与落盘行为。"""

    @abstractmethod
    def get_json_writer(self, save_directory: str, file_name: str) -> object:
        """构造描述 JSON 所用的 ``JsonWriter``（路径、文件名、写入策略由实现决定）。"""
        raise NotImplementedError

    __all__ = ["AscendV1JsonWriterInfra"]
