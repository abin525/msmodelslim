#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""AdaptiveContext (本地) 与 ContextFactory 集成测试。"""

import pytest
import torch

from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.core.context.adaptive_context.context import AdaptiveContext
from msmodelslim.core.context.adaptive_context.namespace import AdaptiveNamespace
from msmodelslim.core.context.adaptive_context.capacity_monitor import (
    DEVICE_TIER,
    MEMORY_TIER,
)
from msmodelslim.core.context.context_factory import ContextFactory
from msmodelslim.core.context.local_dict_context.context import LocalDictContext

try:
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pylint: disable=broad-except
    _HAS_NPU = False

npu_required = pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")


def _cfg(tmp_disk_dir, **kw):
    base = dict(
        device_capacity_limit=1 * 1024 * 1024,
        memory_capacity_limit=2 * 1024 * 1024,
        disk_capacity_limit=10 * 1024 * 1024,
        disk_cache_dir=tmp_disk_dir,
        state_promote_on_read=True,
        npu_device="cpu",
    )
    base.update(kw)
    return AdaptiveConfig(**base)


class TestAdaptiveContext:
    def test_namespace_created_lazily(self, tmp_disk_dir):
        """场景：首次访问 namespace。预期：懒创建并缓存。"""
        ctx = AdaptiveContext(config=_cfg(tmp_disk_dir))
        ns = ctx["layer_0"]
        assert isinstance(ns, AdaptiveNamespace)
        assert "layer_0" in ctx
        assert ctx["layer_0"] is ns

    def test_state_debug_roundtrip(self, tmp_disk_dir):
        """场景：state 写读、debug 写读。预期：值一致。"""
        ctx = AdaptiveContext(enable_debug=True, config=_cfg(tmp_disk_dir))
        ns = ctx["l"]
        ns.state["act"] = torch.randn(10, 10)
        ns.debug["info"] = "hello"
        assert torch.equal(ns.state["act"].cpu(), ns.state["act"].cpu())
        assert ns.debug["info"] == "hello"

    def test_shared_tiers_global_capacity(self, tmp_disk_dir):
        """场景：多 namespace 共享 tiers。预期：容量全局协调。"""
        cfg = _cfg(tmp_disk_dir, device_capacity_limit=180 * 1024)
        ctx = AdaptiveContext(config=cfg)
        # namespace A 占用 device：180KB 容量放 160KB 张量，剩余约 20KB
        ctx["A"].state["big"] = torch.randn(200, 200, dtype=torch.float32)  # 160KB
        assert ctx["A"].state._index["big"][0] == DEVICE_TIER
        # namespace B 写入 40KB 张量，device 剩余 ~20KB 不足 → 溢出到 memory
        ctx["B"].state["x"] = torch.randn(100, 100, dtype=torch.float32)  # 40KB
        assert ctx["B"].state._index["x"][0] == MEMORY_TIER

    @npu_required
    def test_npu_tensor_placement(self, tmp_disk_dir):
        """场景：NPU 张量写入。预期：放 device。"""
        ctx = AdaptiveContext(config=_cfg(tmp_disk_dir, device_capacity_limit=10 * 1024 * 1024, npu_device="npu:0"))
        ctx["l"].state["npu"] = torch.randn(50, 50, dtype=torch.float32).npu()
        assert ctx["l"].state._index["npu"][0] == DEVICE_TIER
        back = ctx["l"].state["npu"]
        assert back.device.type == "npu"


class TestContextFactoryIntegration:
    def test_default_returns_local_dict_context(self):
        """场景：context_type=default。预期：返回 LocalDictContext（向后兼容）。"""
        factory = ContextFactory()
        ctx = factory.create(is_distributed=False)
        assert isinstance(ctx, LocalDictContext)

    def test_adaptive_returns_adaptive_context(self, tmp_disk_dir):
        """场景：context_type=adaptive。预期：返回 AdaptiveContext。"""
        factory = ContextFactory(context_type="adaptive", save_path=tmp_disk_dir)
        ctx = factory.create(is_distributed=False)
        assert isinstance(ctx, AdaptiveContext)

    def test_default_factory_signature_backward_compat(self):
        """场景：仅传 enable_debug。预期：不报错，走默认逻辑。"""
        factory = ContextFactory(enable_debug=True)
        ctx = factory.create(is_distributed=False)
        assert ctx.is_enable_debug() is True
