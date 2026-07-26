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

adaptive_context.config_loader
==============================

读取 ``config/config.ini`` 的 ``[Context:Adaptive]`` 段，构建 :class:`AdaptiveConfig`。

支持的容量写法：纯数字（字节）或带 ``K/M/G/T`` 后缀（不区分大小写，1024 进制）。
段或选项缺失时使用设计文档默认值（片上 500M / 内存 5G / 硬盘 20G）。
"""

import os
import re
from configparser import ConfigParser
from dataclasses import dataclass, field
from typing import Optional

from msmodelslim.utils.exception import ConfigError

SECTION_CONTEXT_ADAPTIVE = "Context:Adaptive"

DEFAULT_DEVICE_CAPACITY = 500 * 1024 * 1024
DEFAULT_MEMORY_CAPACITY = 5 * 1024 * 1024 * 1024
DEFAULT_DISK_CAPACITY = 20 * 1024 * 1024 * 1024
DEFAULT_STATE_PROMOTE_ON_READ = True

_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([KMGT]?)\s*$", re.IGNORECASE)
_UNIT_FACTOR = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}


def parse_size(raw: str) -> int:
    """将 ``"500M"`` / ``"5G"`` / ``"1024"`` 解析为字节数。"""
    if raw is None:
        raise ConfigError("Capacity value is None.")
    match = _SIZE_RE.match(str(raw))
    if not match:
        raise ConfigError(
            "Invalid capacity value: %r. Expected like '500M', '5G' or '1024'." % raw,
            action="Please check [Context:Adaptive] in config.ini.",
        )
    number = float(match.group(1))
    unit = match.group(2).upper()
    return int(number * _UNIT_FACTOR[unit])


def _config_path() -> str:
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(cur_dir, "..", "..", "..", "..", "config", "config.ini"))


@dataclass
class AdaptiveConfig:
    """自适应上下文配置。"""
    device_capacity_limit: int = DEFAULT_DEVICE_CAPACITY
    memory_capacity_limit: int = DEFAULT_MEMORY_CAPACITY
    disk_capacity_limit: int = DEFAULT_DISK_CAPACITY
    disk_cache_dir: str = ""
    state_promote_on_read: bool = DEFAULT_STATE_PROMOTE_ON_READ
    npu_device: str = ""

    def resolve_disk_dir(self, save_path: Optional[str] = None) -> str:
        """返回硬盘缓存根目录。留空则用 ``<save_path>/.adaptive_context_cache``。"""
        if self.disk_cache_dir:
            return self.disk_cache_dir
        base = save_path or os.getcwd()
        return os.path.join(base, ".adaptive_context_cache")

    def resolve_npu_device(self) -> str:
        """返回 NPU 设备号。留空则默认 ``npu:0``。

        传入 ``cpu`` 时透传（用于测试环境，避免 NPU 初始化导致 fork 冲突）。
        """
        if self.npu_device:
            dev = self.npu_device.strip()
            if dev.startswith("npu") or dev.startswith("cpu"):
                return dev
            return "npu:" + dev
        return "npu:0"


def _get_bool(value: str, default: bool) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def load_adaptive_config(file_config: Optional[ConfigParser] = None,
                         config_path: Optional[str] = None) -> AdaptiveConfig:
    """加载 ``[Context:Adaptive]`` 配置；段缺失时返回全默认值。

    Args:
        file_config: 已读取的 ``ConfigParser``；留空则自行读取 ``config/config.ini``。
        config_path: 指定配置文件路径；留空则用默认路径。
    """
    if file_config is None:
        file_config = ConfigParser()
        path = config_path or _config_path()
        if os.path.exists(path):
            file_config.read(path)

    cfg = AdaptiveConfig()
    if not file_config.has_section(SECTION_CONTEXT_ADAPTIVE):
        return cfg

    def _get(key: str, fallback: str = "") -> str:
        if file_config.has_option(SECTION_CONTEXT_ADAPTIVE, key):
            return file_config.get(SECTION_CONTEXT_ADAPTIVE, key)
        return fallback

    raw_device = _get("device_capacity_limit")
    if raw_device.strip():
        cfg.device_capacity_limit = parse_size(raw_device)
    raw_memory = _get("memory_capacity_limit")
    if raw_memory.strip():
        cfg.memory_capacity_limit = parse_size(raw_memory)
    raw_disk = _get("disk_capacity_limit")
    if raw_disk.strip():
        cfg.disk_capacity_limit = parse_size(raw_disk)
    cfg.disk_cache_dir = _get("disk_cache_dir").strip()
    cfg.state_promote_on_read = _get_bool(
        _get("state_promote_on_read"), DEFAULT_STATE_PROMOTE_ON_READ
    )
    cfg.npu_device = _get("npu_device").strip()
    return cfg
