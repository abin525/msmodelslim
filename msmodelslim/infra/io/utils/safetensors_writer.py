#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Safetensors 单文件 / 分片写入工具。
"""

import torch
from safetensors.torch import save_file

from msmodelslim.utils.security import get_valid_write_path, SafeWriteUmask


class SafetensorsWriter:
    def __init__(self, logger, file_path):
        self.logger = logger
        file_path = get_valid_write_path(file_path, extensions=['safetensors'])
        self.file_path = file_path
        self.safetensors_weight = {}

    def write(self, key: str, value: torch.Tensor):
        self.safetensors_weight[key] = value.cpu().contiguous()

    def close(self):
        with SafeWriteUmask(umask=0o377):
            save_file(self.safetensors_weight, self.file_path)
        self.logger.info(f'Save safetensors to {self.file_path} successfully')



__all__ = ["SafetensorsWriter"]
