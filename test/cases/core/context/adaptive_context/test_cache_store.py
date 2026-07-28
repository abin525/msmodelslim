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
    LocalTieredCacheStore,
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

    def test_promote_put_failure_keeps_data(self, tmp_disk_dir, monkeypatch):
        """场景：提升时目标层 put 失败。预期：数据保留在原层，仍可读取（不丢失）。"""
        store = _build_store(tmp_disk_dir, device_cap=180 * 1024,
                             memory_cap=10 * 1024 * 1024, promote_on_read=True)
        store["fill"] = torch.randn(200, 200, dtype=torch.float32)  # 160KB → device
        t = torch.randn(100, 100, dtype=torch.float32)  # 40KB → memory
        store["m"] = t
        assert store._index["m"][0] == MEMORY_TIER
        del store["fill"]  # 腾出 device，触发下次读时提升
        # 模拟目标层写入失败（如空间不足/IO 错误）
        def _fail_put(key, value):
            raise OSError("mock put failure")
        monkeypatch.setattr(store._tiers[DEVICE_TIER], "put", _fail_put)
        got = store["m"]  # 提升失败不抛异常
        assert torch.equal(got, t)
        # 数据仍在 memory 层，未丢失，可再次读取
        assert store._index["m"][0] == MEMORY_TIER
        assert torch.equal(store["m"], t)

    def test_promote_delete_failure_keeps_data_in_target(self, tmp_disk_dir, monkeypatch):
        """场景：提升时目标层 put 成功、旧层 delete 失败。预期：数据已在目标层可读，不抛异常。"""
        store = _build_store(tmp_disk_dir, device_cap=180 * 1024,
                             memory_cap=10 * 1024 * 1024, promote_on_read=True)
        store["fill"] = torch.randn(200, 200, dtype=torch.float32)  # device 160KB
        t = torch.randn(100, 100, dtype=torch.float32)  # 40KB → memory
        store["m"] = t
        del store["fill"]  # 腾出 device，触发下次读时提升
        # 提升时 put 到 device 成功，但旧层 memory 的 delete 失败（如 IO 错误）
        def _fail_delete(key):
            raise OSError("mock delete failure")
        monkeypatch.setattr(store._tiers[MEMORY_TIER], "delete", _fail_delete)
        got = store["m"]  # 不抛异常
        assert torch.equal(got, t)
        # 提升成功：index 指向 device，数据在 device 可重复读取
        assert store._index["m"][0] == DEVICE_TIER
        assert torch.equal(store["m"], t)

    def test_promote_delete_failure_no_global_leak(self, tmp_disk_dir, monkeypatch):
        """场景：分布式提升时旧层 delete 失败。预期：全局计数器不漏减（残留副本仍占旧层空间）。"""
        import multiprocessing as mp
        glock = mp.Lock()
        gmem = mp.Value('q', 0, lock=False)
        tiers = {
            DEVICE_TIER: DeviceStorage(capacity_limit=180 * 1024, device="cpu"),
            MEMORY_TIER: MemoryStorage(capacity_limit=10 * 1024 * 1024),
            DISK_TIER: DiskStorage(capacity_limit=10 * 1024 * 1024, root_dir=tmp_disk_dir),
        }
        monitor = CapacityMonitor(tiers, global_memory_used=gmem)
        store = LocalTieredCacheStore(tiers, monitor, promote_on_read=True,
                                      global_lock=glock, global_memory_used=gmem)
        store["fill"] = torch.randn(200, 200, dtype=torch.float32)  # device 160KB
        t = torch.randn(100, 100, dtype=torch.float32)  # 40KB → memory
        store["m"] = t
        assert store._index["m"][0] == MEMORY_TIER
        # m 写入 memory 层，全局 memory 计数应为 40KB（fill 在 device 不入全局账）
        assert gmem.value == t.nbytes
        del store["fill"]  # 腾出 device
        # 提升时 put 到 device 成功，但 memory 层 delete 失败
        def _fail_delete(key):
            raise OSError("mock delete failure")
        monkeypatch.setattr(store._tiers[MEMORY_TIER], "delete", _fail_delete)
        got = store["m"]  # 不抛异常
        assert torch.equal(got, t)
        assert store._index["m"][0] == DEVICE_TIER
        # delete 失败 → 全局 memory 计数不应被扣减（残留副本仍占 memory 空间，账目须一致）
        assert gmem.value == t.nbytes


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
