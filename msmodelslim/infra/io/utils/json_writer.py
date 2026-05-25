#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
内存聚合若干 prefix→描述，最终在 ``close()`` 时写入单个 JSON。

使用与框架一致的 :func:`msmodelslim.utils.security.json_safe_dump` 校验策略。
"""

from __future__ import annotations

import os

from msmodelslim.utils.security import json_safe_dump


class JsonWriter:
    def __init__(self, save_directory: str, file_name: str):
        self.save_directory = save_directory
        self.file_name = file_name
        self.value_map: dict[str, object] = {}

    def write(self, prefix: str, desc: object) -> None:
        self.value_map[prefix] = desc

    def close(self) -> None:
        json_safe_dump(self.value_map, os.path.join(self.save_directory, self.file_name), indent=4)


__all__ = ["JsonWriter"]
