#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import os

from ascend_utils.common.security import json_safe_dump


class JsonWriter:
    def __init__(self, save_directory: str, file_name: str):
        self.save_directory = save_directory
        self.file_name = file_name
        self.value_map = {}

    def write(self, prefix: str, desc: object):
        self.value_map[prefix] = desc

    def close(self):
        json_safe_dump(self.value_map, os.path.join(self.save_directory, self.file_name), indent=4)


__all__ = ["JsonWriter"]
