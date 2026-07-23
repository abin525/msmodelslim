#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""DistributedTieredCacheStore 单元测试。

验证本地 device + 远程 memory/disk 的分流逻辑（不依赖 NPU/fork），
用 MockRemoteStore 模拟 PeercredProxy。
"""

import pytest
import torch

from msmodelslim.core.context.adaptive_context.cache_store import (
    DistributedTieredCacheStore,
)
from msmodelslim.core.context.adaptive_context.storage_tier import DeviceStorage
from msmodelslim.utils.exception import SchemaValidateError


class MockRemoteStore:
    """模拟 PeercredProxy：记录所有操作，便于断言。"""

    def __init__(self):
        self._store = {}
        self.set_count = 0
        self.get_count = 0
        self.del_count = 0

    def __setitem__(self, key, value):
        self._store[key] = value
        self.set_count += 1

    def __getitem__(self, key):
        self.get_count += 1
        return self._store[key]

    def __delitem__(self, key):
        del self._store[key]
        self.del_count += 1

    def __contains__(self, key):
        return key in self._store

    def __len__(self):
        return len(self._store)

    def __iter__(self):
        return iter(self._store)

    def keys(self):
        return list(self._store.keys())


def _build(local_cap=10 * 1024 * 1024, promote=True, write_low=False):
    local_device = DeviceStorage(capacity_limit=local_cap, device="cpu")
    remote = MockRemoteStore()
    store = DistributedTieredCacheStore(
        local_device=local_device,
        remote_store=remote,
        promote_on_read=promote,
        write_low_first=write_low,
    )
    return store, remote, local_device


class TestPlacement:
    def test_tensor_small_goes_local_device(self):
        """小张量放得下本地 device → 零 RPC。"""
        store, remote, _ = _build()
        t = torch.randn(10, 10, dtype=torch.float32)
        store["k"] = t
        assert store._index["k"][0] == "local"
        assert remote.set_count == 0
        assert torch.equal(store["k"], t)

    def test_tensor_big_spills_remote(self):
        """张量超过本地 device → 下放远程。"""
        store, remote, _ = _build(local_cap=100)
        t = torch.randn(100, 100, dtype=torch.float32)  # 40KB > 100B
        store["k"] = t
        assert store._index["k"][0] == "remote"
        assert remote.set_count == 1

    def test_non_tensor_goes_remote(self):
        """非张量跳过本地 device → 写远程。"""
        store, remote, _ = _build()
        store["d"] = {"x": 1}
        assert store._index["d"][0] == "remote"
        assert remote.set_count == 1
        assert store["d"] == {"x": 1}

    def test_write_low_first_skips_local(self):
        """debug write_low_first=True → 张量也直接写远程低层。"""
        store, remote, _ = _build(write_low=True)
        t = torch.randn(10, 10, dtype=torch.float32)
        store["k"] = t
        assert store._index["k"][0] == "remote"
        assert remote.set_count == 1


class TestPromoteOnRead:
    def test_promote_remote_to_local(self):
        """读时提升：远程张量读后迁回本地 device。"""
        store, remote, _ = _build(local_cap=10 * 1024 * 1024, promote=True)
        t = torch.randn(10, 10, dtype=torch.float32)
        # 先放远程
        store._remote["k"] = t
        store._index["k"] = ("remote", t.nbytes, True)
        # 读取 → 触发提升
        back = store["k"]
        assert store._index["k"][0] == "local"
        assert "k" not in remote._store
        assert torch.equal(back, t)

    def test_no_promote_when_disabled(self):
        """promote_on_read=False → 读后仍在远程。"""
        store, remote, _ = _build(promote=False)
        t = torch.randn(10, 10, dtype=torch.float32)
        store._remote["k"] = t
        store._index["k"] = ("remote", t.nbytes, True)
        _ = store["k"]
        assert store._index["k"][0] == "remote"
        assert "k" in remote._store

    def test_no_promote_when_local_full(self):
        """本地 device 放不下 → 不提升。"""
        store, remote, _ = _build(local_cap=100, promote=True)
        t = torch.randn(100, 100, dtype=torch.float32)  # 40KB > 100B
        store._remote["k"] = t
        store._index["k"] = ("remote", t.nbytes, True)
        _ = store["k"]
        assert store._index["k"][0] == "remote"


class TestDeleteAndEvict:
    def test_delitem_local(self):
        """删除本地数据 → 释放本地 device。"""
        store, _, _ = _build()
        store["k"] = torch.randn(10, 10)
        del store["k"]
        assert "k" not in store

    def test_delitem_remote(self):
        """删除远程数据 → 经 RPC 删 server。"""
        store, remote, _ = _build()
        store["k"] = {"x": 1}  # 非张量 → remote
        del store["k"]
        assert "k" not in remote

    def test_overwrite_evicts_old(self):
        """覆盖写：旧值在本地，新值下放远程 → 先删本地再写远程。"""
        store, remote, _ = _build(local_cap=10 * 1024 * 1024)
        store["k"] = torch.randn(10, 10)  # local
        assert store._index["k"][0] == "local"
        # 覆盖为非张量 → remote
        store["k"] = {"meta": 1}
        assert store._index["k"][0] == "remote"
        assert remote.set_count == 1


class TestProtocol:
    def test_len_and_iter(self):
        store, _, _ = _build()
        store["a"] = torch.randn(5, 5)
        store["b"] = {"x": 1}
        assert len(store) == 2
        assert set(store) == {"a", "b"}

    def test_contains(self):
        store, _, _ = _build()
        store["k"] = torch.randn(5, 5)
        assert "k" in store
        assert "missing" not in store

    def test_missing_key_raises(self):
        store, _, _ = _build()
        with pytest.raises(KeyError):
            store["missing"]

    def test_rejects_non_whitelist(self):
        store, _, _ = _build()
        with pytest.raises(SchemaValidateError):
            store["k"] = object()
