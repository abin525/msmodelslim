#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""LocalTieredCacheStore 单元测试。

验证分布式场景下每 rank 本地三级缓存的选层逻辑 + 全局统计变量按需同步逻辑
（不依赖 NPU/fork），用 MockGlobalValue 模拟 multiprocessing.Value。
"""

import pytest
import torch

from msmodelslim.core.context.adaptive_context.cache_store import (
    LocalTieredCacheStore,
)
from msmodelslim.core.context.adaptive_context.capacity_monitor import (
    CapacityMonitor,
    DEVICE_TIER,
    MEMORY_TIER,
    DISK_TIER,
)
from msmodelslim.core.context.adaptive_context.context import build_tiers
from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.utils.exception import ContextCapacityError, SchemaValidateError


class MockLock:
    """模拟 multiprocessing.Lock 的上下文管理器。"""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class MockGlobalValue:
    """模拟 multiprocessing.Value('q', 0, lock=False)，仅保留 .value 属性。"""

    def __init__(self, initial=0):
        self.value = initial


def _make_globals():
    """构造一组全局统计变量（lock + 2 个 value），默认 0。"""
    return MockLock(), MockGlobalValue(0), MockGlobalValue(0)


def _build_store(device_cap=10 * 1024 * 1024, mem_cap=10 * 1024 * 1024,
                 disk_cap=50 * 1024 * 1024, promote=True, write_low=False,
                 global_lock=None, global_memory_used=None, global_disk_used=None,
                 tmp_path=None):
    config = AdaptiveConfig(
        device_capacity_limit=device_cap,
        memory_capacity_limit=mem_cap,
        disk_capacity_limit=disk_cap,
    )
    tiers = build_tiers(config, save_path=str(tmp_path) if tmp_path else None,
                        device="cpu")
    monitor = CapacityMonitor(tiers, global_memory_used=global_memory_used,
                              global_disk_used=global_disk_used)
    store = LocalTieredCacheStore(
        tiers=tiers,
        monitor=monitor,
        promote_on_read=promote,
        write_low_first=write_low,
        global_lock=global_lock,
        global_memory_used=global_memory_used,
        global_disk_used=global_disk_used,
    )
    return store, monitor, tiers


class TestLocalPlacement:
    """数据读写全部在本地 tiers 完成，零 IPC。"""

    def test_tensor_goes_device(self, tmp_path):
        store, _, _ = _build_store(tmp_path=tmp_path)
        t = torch.randn(10, 10, dtype=torch.float32)
        store["k"] = t
        assert store._index["k"][0] == DEVICE_TIER
        assert torch.equal(store["k"], t)

    def test_tensor_spills_memory(self, tmp_path):
        store, _, _ = _build_store(device_cap=100, tmp_path=tmp_path)
        t = torch.randn(100, 100, dtype=torch.float32)  # 40KB > 100B
        store["k"] = t
        assert store._index["k"][0] == MEMORY_TIER

    def test_tensor_spills_disk(self, tmp_path):
        store, _, _ = _build_store(device_cap=100, mem_cap=100, tmp_path=tmp_path)
        t = torch.randn(100, 100, dtype=torch.float32)  # 40KB > 200B
        store["k"] = t
        assert store._index["k"][0] == DISK_TIER

    def test_non_tensor_skips_device(self, tmp_path):
        store, _, _ = _build_store(tmp_path=tmp_path)
        store["d"] = {"x": 1}
        assert store._index["d"][0] == MEMORY_TIER

    def test_write_low_first_prefers_disk(self, tmp_path):
        store, _, _ = _build_store(write_low=True, tmp_path=tmp_path)
        t = torch.randn(10, 10, dtype=torch.float32)
        store["k"] = t
        assert store._index["k"][0] == DISK_TIER

    def test_exhausted_raises(self, tmp_path):
        store, _, _ = _build_store(device_cap=0, mem_cap=0, disk_cap=0, tmp_path=tmp_path)
        with pytest.raises(ContextCapacityError):
            store["k"] = torch.randn(10, 10)

    def test_rejects_non_whitelist(self, tmp_path):
        store, _, _ = _build_store(tmp_path=tmp_path)
        with pytest.raises(SchemaValidateError):
            store["k"] = object()


class TestPromoteOnRead:
    def test_promote_memory_to_device(self, tmp_path):
        store, _, _ = _build_store(device_cap=10 * 1024 * 1024, tmp_path=tmp_path)
        t = torch.randn(10, 10, dtype=torch.float32)
        # 先放 memory
        store._tiers[MEMORY_TIER].put(store._internal_key("k"), t)
        store._index["k"] = (MEMORY_TIER, t.nbytes, True)
        # 读取 → 提升到 device
        back = store["k"]
        assert store._index["k"][0] == DEVICE_TIER
        assert torch.equal(back, t)

    def test_no_promote_when_disabled(self, tmp_path):
        store, _, _ = _build_store(promote=False, tmp_path=tmp_path)
        t = torch.randn(10, 10, dtype=torch.float32)
        store._tiers[MEMORY_TIER].put(store._internal_key("k"), t)
        store._index["k"] = (MEMORY_TIER, t.nbytes, True)
        _ = store["k"]
        assert store._index["k"][0] == MEMORY_TIER


class TestGlobalStatsSync:
    """写入/删除/提升后按需同步全局计数器（memory_used / disk_used）。"""

    def test_memory_write_updates_global(self, tmp_path):
        """非张量落 memory → global_memory_used 增加，disk 不变。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(global_lock=glock, global_memory_used=gmem,
                                   global_disk_used=gdisk, tmp_path=tmp_path)
        store["d"] = {"x": 1}
        assert gmem.value > 0
        assert gdisk.value == 0

    def test_disk_write_updates_global(self, tmp_path):
        """张量下放 disk → global_disk_used 增加。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(device_cap=100, mem_cap=100,
                                   global_lock=glock, global_memory_used=gmem,
                                   global_disk_used=gdisk, tmp_path=tmp_path)
        store["k"] = torch.randn(100, 100, dtype=torch.float32)
        assert gdisk.value > 0

    def test_device_write_skips_global(self, tmp_path):
        """张量落 device（NPU）→ 不入全局账，两个计数器均为 0。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(global_lock=glock, global_memory_used=gmem,
                                   global_disk_used=gdisk, tmp_path=tmp_path)
        store["k"] = torch.randn(10, 10, dtype=torch.float32)
        assert store._index["k"][0] == DEVICE_TIER
        assert gmem.value == 0
        assert gdisk.value == 0

    def test_delete_decrements_global(self, tmp_path):
        """删除 memory 数据 → global_memory_used 回退为 0。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(global_lock=glock, global_memory_used=gmem,
                                   global_disk_used=gdisk, tmp_path=tmp_path)
        store["d"] = {"x": 1}
        assert gmem.value > 0
        del store["d"]
        assert gmem.value == 0

    def test_promote_updates_global(self, tmp_path):
        """memory→device 提升 → memory 计数回退（device 不入账）。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(device_cap=10 * 1024 * 1024,
                                   global_lock=glock, global_memory_used=gmem,
                                   global_disk_used=gdisk, tmp_path=tmp_path)
        t = torch.randn(10, 10, dtype=torch.float32)
        # 直接放 memory 并登记，触发提升
        store._tiers[MEMORY_TIER].put(store._internal_key("k"), t)
        store._index["k"] = (MEMORY_TIER, t.nbytes, True)
        # 手动同步一次 memory 计数（模拟先写入 memory 的状态）
        store._update_global(MEMORY_TIER, t.nbytes, +1)
        assert gmem.value > 0
        _ = store["k"]  # 触发提升到 device
        assert store._index["k"][0] == DEVICE_TIER
        assert gmem.value == 0  # memory 已回退，device 不入账

    def test_evict_decrements_global(self, tmp_path):
        """覆盖写入同 key → evict 旧值回退 memory 计数。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(global_lock=glock, global_memory_used=gmem,
                                   global_disk_used=gdisk, tmp_path=tmp_path)
        store["d"] = {"x": 1}
        first_mem = gmem.value
        assert first_mem > 0
        # 覆盖写入 → evict 旧 memory 值 + 写新 memory 值
        store["d"] = {"y": 2}
        assert gmem.value > 0  # 新值已计入

    def test_no_global_no_error(self, tmp_path):
        """无全局变量（单进程模式）时写入不报错。"""
        store, _, _ = _build_store(global_lock=None, global_memory_used=None,
                                   global_disk_used=None, tmp_path=tmp_path)
        store["k"] = torch.randn(10, 10, dtype=torch.float32)
        store["d"] = {"x": 1}
        del store["k"]


class TestGlobalStats:
    """CapacityMonitor.get_global_stats 读取全局计数器。"""

    def test_get_global_stats_returns_dict(self, tmp_path):
        glock, gmem, gdisk = _make_globals()
        gmem.value = 1024
        gdisk.value = 2048
        store, monitor, _ = _build_store(global_lock=glock, global_memory_used=gmem,
                                         global_disk_used=gdisk, tmp_path=tmp_path)
        result = monitor.get_global_stats()
        assert result is not None
        assert result["memory_used"] == 1024
        assert result["disk_used"] == 2048

    def test_get_global_stats_none_when_no_global(self, tmp_path):
        store, monitor, _ = _build_store(global_lock=None, global_memory_used=None,
                                         global_disk_used=None, tmp_path=tmp_path)
        assert monitor.get_global_stats() is None


class TestProtocol:
    def test_len_iter_contains(self, tmp_path):
        store, _, _ = _build_store(tmp_path=tmp_path)
        store["a"] = torch.randn(5, 5)
        store["b"] = {"x": 1}
        assert len(store) == 2
        assert set(store) == {"a", "b"}
        assert "a" in store and "missing" not in store

    def test_delete(self, tmp_path):
        store, _, _ = _build_store(tmp_path=tmp_path)
        store["k"] = torch.randn(5, 5)
        del store["k"]
        assert "k" not in store
