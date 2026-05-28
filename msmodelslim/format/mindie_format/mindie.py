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

MindIE 落盘格式配置（占位）；运行时由 core ``MindIEFormatSaver`` 处理。
"""

from __future__ import annotations

from typing import Literal

from msmodelslim.format.interface import QuantFormatConfig


class MindIEQuantFormatConfig(QuantFormatConfig):
    """与 core ``MindIEFormatConfig`` 字段对齐的格式配置。"""

    type: Literal["mindie_format_saver"] = "mindie_format_saver"
    part_file_size: int = 4


__all__ = [
    "MindIEQuantFormatConfig",
]
