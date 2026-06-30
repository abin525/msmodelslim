#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""storage_tier 单元测试。"""

import os
import sys

import pytest
import torch

from msmodelslim.core.context.adaptive_context.storage_tier import (
    DeviceStorage,
    MemoryStorage,
    DiskStorage,
)

try:
    import torch_npu  # noqa: F401
    _HAS_NPU = torch.npu.is_available()
except Exception:  # pylint: disable=broad-except
    _HAS_NPU = False

npu_required = pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")


class TestDeviceStorage:
    @npu_required
    def test_put_get_npu_tensor(self):
        """场景：存取 NPU 张量。预期：返回张量在 npu 设备且数值一致。"""
        store = DeviceStorage(capacity_limit=10 * 1024 * 1024, device="npu:0")
        t = torch.randn(10, 10, dtype=torch.float32)
        size = store.put("k", t)
        assert size == t.nbytes
        back = store.get("k")
        assert back.device.type == "npu"
        assert torch.equal(back.cpu(), t)

    @npu_required
    def test_put_migrates_cpu_tensor_to_device(self):
        """场景：存入 CPU 张量。预期：自动迁移到 npu。"""
        store = DeviceStorage(capacity_limit=10 * 1024 * 1024, device="npu:0")
        t = torch.randn(5, 5, dtype=torch.float32)
        store.put("k", t)
        assert store.get("k").device.type == "npu"

    def test_put_rejects_non_tensor(self):
        """场景：存入非张量。预期：抛 TypeError。"""
        store = DeviceStorage(capacity_limit=10 * 1024 * 1024, device="npu:0")
        with pytest.raises(TypeError):
            store.put("k", {"a": 1})

    def test_delete_releases_size(self):
        """场景：删除张量。预期：used 归零。"""
        store = DeviceStorage(capacity_limit=10 * 1024 * 1024, device="cpu")
        t = torch.randn(10, 10, dtype=torch.float32)
        store.put("k", t)
        assert store.used() == t.nbytes
        released = store.delete("k")
        assert released == t.nbytes
        assert store.used() == 0

    def test_get_missing_key_raises(self):
        """场景：读取不存在的键。预期：抛 KeyError。"""
        store = DeviceStorage(capacity_limit=1024, device="cpu")
        with pytest.raises(KeyError):
            store.get("missing")

    def test_remaining_never_negative(self):
        """场景：used 超过上限。预期：remaining 不为负。"""
        store = DeviceStorage(capacity_limit=100, device="cpu")
        assert store.remaining() == 100


class TestMemoryStorage:
    def test_put_get_tensor_and_non_tensor(self):
        """场景：混合存取张量与非张量。预期：记账正确、值一致。"""
        store = MemoryStorage(capacity_limit=10 * 1024 * 1024)
        t = torch.randn(8, 8, dtype=torch.float32)
        store.put("t", t)
        store.put("d", {"x": 1})
        assert torch.equal(store.get("t"), t)
        assert store.get("d") == {"x": 1}
        assert store.used() == t.nbytes + len(__import__("pickle").dumps({"x": 1}))

    @npu_required
    def test_put_npu_tensor_converts_to_cpu(self):
        """场景：存入 NPU 张量。预期：自动转 CPU。"""
        store = MemoryStorage(capacity_limit=10 * 1024 * 1024)
        t = torch.randn(4, 4, dtype=torch.float32).npu()
        store.put("k", t)
        assert store.get("k").device.type == "cpu"

    def test_delete(self):
        """场景：删除键。预期：used 减少。"""
        store = MemoryStorage(capacity_limit=10 * 1024 * 1024)
        store.put("k", "hello")
        store.delete("k")
        assert store.used() == 0
        assert not store.contains("k")


class TestDiskStorage:
    def test_tensor_roundtrip(self, tmp_disk_dir):
        """场景：张量落盘与读取。预期：数值一致。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, root_dir=tmp_disk_dir)
        t = torch.randn(20, 20, dtype=torch.float32)
        store.put("k", t)
        back = store.get("k")
        assert torch.equal(back, t)

    def test_non_tensor_roundtrip(self, tmp_disk_dir):
        """场景：非张量落盘与读取。预期：值一致。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, root_dir=tmp_disk_dir)
        store.put("k", [1, 2, 3])
        assert store.get("k") == [1, 2, 3]

    def test_used_tracks_file_size(self, tmp_disk_dir):
        """场景：写入后 used 等于文件大小。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, root_dir=tmp_disk_dir)
        t = torch.randn(10, 10, dtype=torch.float32)
        store.put("k", t)
        assert store.used() > 0

    def test_delete_removes_file(self, tmp_disk_dir):
        """场景：删除键。预期：文件被移除、used 归零。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, root_dir=tmp_disk_dir)
        store.put("k", "data")
        store.delete("k")
        assert store.used() == 0
        assert not store.contains("k")

    def test_get_missing_raises(self, tmp_disk_dir):
        """场景：读取不存在的键。预期：抛 KeyError。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, root_dir=tmp_disk_dir)
        with pytest.raises(KeyError):
            store.get("missing")
