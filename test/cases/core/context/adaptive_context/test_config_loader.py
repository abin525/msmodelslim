#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""config_loader 单元测试。"""

import pytest

from msmodelslim.core.context.adaptive_context.config_loader import (
    AdaptiveConfig,
    parse_size,
    load_adaptive_config,
    DEFAULT_DEVICE_CAPACITY,
    DEFAULT_MEMORY_CAPACITY,
    DEFAULT_DISK_CAPACITY,
)
from msmodelslim.utils.exception import ConfigError


class TestParseSize:
    def test_parse_size_plain_number(self):
        """场景：纯数字。预期：按字节解析。"""
        assert parse_size("1024") == 1024

    def test_parse_size_with_k_suffix(self):
        """场景：K 后缀。预期：1024 进制。"""
        assert parse_size("1K") == 1024
        assert parse_size("1k") == 1024

    def test_parse_size_with_m_suffix(self):
        """场景：M 后缀。"""
        assert parse_size("500M") == 500 * 1024 * 1024

    def test_parse_size_with_g_suffix(self):
        """场景：G 后缀。"""
        assert parse_size("5G") == 5 * 1024 * 1024 * 1024

    def test_parse_size_with_t_suffix(self):
        """场景：T 后缀。"""
        assert parse_size("1T") == 1024 ** 4

    def test_parse_size_invalid_raises(self):
        """场景：非法值。预期：抛 ConfigError。"""
        with pytest.raises(ConfigError):
            parse_size("abc")
        with pytest.raises(ConfigError):
            parse_size("100X")


class TestLoadAdaptiveConfig:
    def test_defaults_when_section_missing(self):
        """场景：配置文件无 [Context:Adaptive] 段。预期：返回全默认值。"""
        from configparser import ConfigParser
        cfg = load_adaptive_config(file_config=ConfigParser())
        assert cfg.device_capacity_limit == DEFAULT_DEVICE_CAPACITY
        assert cfg.memory_capacity_limit == DEFAULT_MEMORY_CAPACITY
        assert cfg.disk_capacity_limit == DEFAULT_DISK_CAPACITY
        assert cfg.state_promote_on_read is True

    def test_loads_from_section(self):
        """场景：配置文件含 [Context:Adaptive] 段。预期：按配置解析。"""
        from configparser import ConfigParser
        cp = ConfigParser()
        cp.read_string(
            "[Context:Adaptive]\n"
            "device_capacity_limit = 50M\n"
            "memory_capacity_limit = 500M\n"
            "disk_capacity_limit = 5G\n"
            "state_promote_on_read = False\n"
            "npu_device = npu:1\n"
        )
        cfg = load_adaptive_config(file_config=cp)
        assert cfg.device_capacity_limit == 50 * 1024 * 1024
        assert cfg.memory_capacity_limit == 500 * 1024 * 1024
        assert cfg.disk_capacity_limit == 5 * 1024 * 1024 * 1024
        assert cfg.state_promote_on_read is False
        assert cfg.resolve_npu_device() == "npu:1"

    def test_resolve_disk_dir_uses_save_path(self):
        """场景：disk_cache_dir 留空。预期：用 <save_path>/.adaptive_context_cache。"""
        cfg = AdaptiveConfig(disk_cache_dir="")
        assert cfg.resolve_disk_dir(save_path="/tmp/quant_out") == "/tmp/quant_out/.adaptive_context_cache"

    def test_resolve_npu_device_defaults_to_npu0(self):
        """场景：npu_device 留空。预期：默认 npu:0。"""
        cfg = AdaptiveConfig(npu_device="")
        assert cfg.resolve_npu_device() == "npu:0"
