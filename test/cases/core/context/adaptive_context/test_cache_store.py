#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""cache_store (TieredCacheStore) 单元测试。"""

from collections.abc import MutableMapping

import pytest
import torch

from msmodelslim.core.context.adaptive_context.capacity_monitor import (
    CapacityMonitor,
    DEVICE_TIER,
    MEMORY_TIER,
    DISK_TIER,
)
from msmodelslim.core.context.adaptive_context.cache_store import (
    TieredCacheStore,
    DebugTieredStore,
)
from msmodelslim.core.context.adaptive_context.storage_tier import (
    DeviceStorage,
    MemoryStorage,
    DiskStorage,
)
from msmodelslim.utils.exception import (
    ContextCapacityError,
    SchemaValidateError,
)

try:
    import torch_npu  # noqa: F401
    _HAS_NPU = torch.npu.is_available()
except Exception:  # pylint: disable=broad-except
    _HAS_NPU = False

npu_required = pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")


def _build_store(tmp_disk_dir, device_cap=1024 * 1024, memory_cap=2 * 1024 * 1024,
                 disk_cap=10 * 1024 * 1024, promote_on_read=True, write_low_first=False):
    tiers = {
        DEVICE_TIER: DeviceStorage(capacity_limit=device_cap, device="cpu"),
        MEMORY_TIER: MemoryStorage(capacity_limit=memory_cap),
        DISK_TIER: DiskStorage(capacity_limit=disk_cap, root_dir=tmp_disk_dir),
    }
    monitor = CapacityMonitor(tiers)
    return TieredCacheStore(tiers, monitor, promote_on_read=promote_on_read,
                            write_low_first=write_low_first)


class TestTieredCacheStoreProtocol:
    def test_is_mutable_mapping(self, tmp_disk_dir):
        """场景：构造 TieredCacheStore。预期：实现 MutableMapping。"""
        store = _build_store(tmp_disk_dir)
        assert isinstance(store, MutableMapping)

    def test_setitem_getitem_basic(self, tmp_disk_dir):
        """场景：写入并读取。预期：值一致。"""
        store = _build_store(tmp_disk_dir)
        store["k"] = 42
        assert store["k"] == 42
        assert len(store) == 1
        assert "k" in store

    def test_iter_keys(self, tmp_disk_dir):
        """场景：迭代键。预期：返回所有键。"""
        store = _build_store(tmp_disk_dir)
        store["a"] = 1
        store["b"] = 2
        assert set(store) == {"a", "b"}

    def test_delitem(self, tmp_disk_dir):
        """场景：删除键。预期：len 减少。"""
        store = _build_store(tmp_disk_dir)
        store["k"] = 1
        del store["k"]
        assert len(store) == 0
        assert "k" not in store


class TestTieredCacheStorePlacement:
    def test_tensor_small_goes_device(self, tmp_disk_dir):
        """场景：小张量。预期：放 device。"""
        store = _build_store(tmp_disk_dir)
        t = torch.randn(10, 10, dtype=torch.float32)
        store["t"] = t
        assert store._index["t"][0] == DEVICE_TIER

    def test_tensor_big_spills_memory(self, tmp_disk_dir):
        """场景：超过 device 的张量。预期：放 memory。"""
        store = _build_store(tmp_disk_dir, device_cap=1024)
        t = torch.randn(100, 100, dtype=torch.float32)  # 40KB > 1KB device
        store["t"] = t
        assert store._index["t"][0] == MEMORY_TIER

    def test_tensor_spills_disk(self, tmp_disk_dir):
        """场景：device、memory 均不足。预期：放 disk。"""
        store = _build_store(tmp_disk_dir, device_cap=0, memory_cap=0)
        t = torch.randn(10, 10, dtype=torch.float32)
        store["t"] = t
        assert store._index["t"][0] == DISK_TIER
        assert torch.equal(store["t"], t)

    def test_non_tensor_skips_device(self, tmp_disk_dir):
        """场景：非张量。预期：放 memory。"""
        store = _build_store(tmp_disk_dir)
        store["d"] = {"x": 1}
        assert store._index["d"][0] == MEMORY_TIER

    def test_setitem_existing_key_evicts_old(self, tmp_disk_dir):
        """场景：覆盖已存在键。预期：先释放旧值再写入。"""
        store = _build_store(tmp_disk_dir, device_cap=1024, memory_cap=10 * 1024 * 1024)
        t1 = torch.randn(10, 10, dtype=torch.float32)  # device
        store["k"] = t1
        assert store._index["k"][0] == DEVICE_TIER
        # 覆盖为大张量 → 应迁到 memory
        t2 = torch.randn(500, 500, dtype=torch.float32)
        store["k"] = t2
        assert store._index["k"][0] == MEMORY_TIER
        assert torch.equal(store["k"], t2)

    def test_capacity_exhausted_raises(self, tmp_disk_dir):
        """场景：三级不足。预期：抛 ContextCapacityError。"""
        store = _build_store(tmp_disk_dir, device_cap=0, memory_cap=0, disk_cap=0)
        with pytest.raises(ContextCapacityError):
            store["k"] = torch.randn(10, 10)


class TestPromoteOnRead:
    def test_promote_memory_to_device(self, tmp_disk_dir):
        """场景：state 读时提升。预期：memory→device。"""
        store = _build_store(tmp_disk_dir, device_cap=180 * 1024, memory_cap=10 * 1024 * 1024,
                             promote_on_read=True)
        # 先填满 device：180KB 容量放 160KB 张量，剩余约 20KB
        store["fill"] = torch.randn(200, 200, dtype=torch.float32)  # 160KB
        assert store._index["fill"][0] == DEVICE_TIER
        # 新张量 40KB > 剩余 ~20KB，溢出到 memory
        store["m"] = torch.randn(100, 100, dtype=torch.float32)  # 40KB
        assert store._index["m"][0] == MEMORY_TIER
        # 删除 fill 释放 device，读 m → 提升到 device
        del store["fill"]
        _ = store["m"]
        assert store._index["m"][0] == DEVICE_TIER

    def test_no_promote_when_disabled(self, tmp_disk_dir):
        """场景：debug 不提升。预期：读后层级不变。"""
        store = _build_store(tmp_disk_dir, device_cap=0, memory_cap=10 * 1024 * 1024,
                             promote_on_read=False)
        t = torch.randn(10, 10, dtype=torch.float32)
        store["k"] = t
        assert store._index["k"][0] == MEMORY_TIER
        _ = store["k"]
        assert store._index["k"][0] == MEMORY_TIER


class TestDebugTieredStore:
    def test_write_low_first(self, tmp_disk_dir):
        """场景：debug write_low_first。预期：张量优先 disk。"""
        tiers = {
            DEVICE_TIER: DeviceStorage(capacity_limit=1024 * 1024, device="cpu"),
            MEMORY_TIER: MemoryStorage(capacity_limit=1024 * 1024),
            DISK_TIER: DiskStorage(capacity_limit=10 * 1024 * 1024, root_dir=tmp_disk_dir),
        }
        monitor = CapacityMonitor(tiers)
        store = DebugTieredStore(tiers, monitor, enable_debug=True)
        store["k"] = torch.randn(10, 10, dtype=torch.float32)
        assert store._index["k"][0] == DISK_TIER

    def test_disabled_when_debug_off(self, tmp_disk_dir):
        """场景：enable_debug=False。预期：不写入。"""
        tiers = {
            DEVICE_TIER: DeviceStorage(capacity_limit=1024 * 1024, device="cpu"),
            MEMORY_TIER: MemoryStorage(capacity_limit=1024 * 1024),
            DISK_TIER: DiskStorage(capacity_limit=10 * 1024 * 1024, root_dir=tmp_disk_dir),
        }
        monitor = CapacityMonitor(tiers)
        store = DebugTieredStore(tiers, monitor, enable_debug=False)
        store["k"] = 1
        assert len(store) == 0


class TestValidation:
    def test_rejects_non_whitelist_type(self, tmp_disk_dir):
        """场景：非法类型。预期：抛 SchemaValidateError。"""
        store = _build_store(tmp_disk_dir)
        with pytest.raises(SchemaValidateError):
            store["k"] = object()

    @npu_required
    def test_allows_npu_tensor(self, tmp_disk_dir):
        """场景：NPU 张量。预期：校验通过。"""
        store = _build_store(tmp_disk_dir, device_cap=10 * 1024 * 1024)
        t = torch.randn(10, 10, dtype=torch.float32).npu()
        store["k"] = t
        assert store._index["k"][0] == DEVICE_TIER

    def test_rejects_unsupported_device(self, tmp_disk_dir):
        """场景：非 cpu/npu 设备张量。预期：抛 SchemaValidateError。"""
        store = _build_store(tmp_disk_dir)
        t = torch.randn(10, 10, dtype=torch.float32, device="cpu").to("meta")
        with pytest.raises(SchemaValidateError):
            store["k"] = t
