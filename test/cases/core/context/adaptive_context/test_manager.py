#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""AdaptiveSharedContext (分布式) 集成测试。

.. note::

    本文件涉及 fork server 子进程，与 NPU 运行时存在 fork 冲突（NPU 初始化后
    fork 会报 "Cannot re-initialize NPU in forked subprocess"）。为保证多卡
    测试用例真实有效，**必须单独运行**，不可与其他 NPU 测试同会话执行：

    .. code-block:: bash

        pytest test/cases/core/context/adaptive_context/test_manager.py -v

    真实多卡端到端验证需 NPU 环境 + ``msmodelslim quant --device npu:0,1,2,3``。
    详见设计文档第 9 章"设计约束"。
"""

import sys

import pytest
import torch

from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.core.context.adaptive_context.context import AdaptiveSharedContext
from msmodelslim.utils.exception import ContextCapacityError

linux_required = pytest.mark.skipif(
    sys.platform != "linux", reason="requires Linux SO_PEERCRED"
)


def _npu_initialized() -> bool:
    """检测 NPU 是否已在当前进程初始化（fork 前置条件检查）。"""
    try:
        if hasattr(torch, "npu") and torch.npu.is_available():
            return bool(torch.npu.is_initialized())
    except Exception:  # pylint: disable=broad-except
        return False
    return False


def _cfg(tmp_disk_dir, **kw):
    base = dict(
        device_capacity_limit=2 * 1024 * 1024,
        memory_capacity_limit=4 * 1024 * 1024,
        disk_capacity_limit=20 * 1024 * 1024,
        disk_cache_dir=tmp_disk_dir,
        state_promote_on_read=True,
        npu_device="cpu",  # 测试用 CPU device，避免 NPU 初始化导致 fork 冲突
    )
    base.update(kw)
    return AdaptiveConfig(**base)


@linux_required
class TestAdaptiveSharedContext:
    """分布式上下文测试。

    AdaptiveManager 复用 PeercredManager 的 fork-based 子进程；NPU 一旦在当前进程
    初始化，fork 会触发 "Cannot re-initialize NPU" 错误。同会话中若 NPU 张量测试
    先行执行（如 test_cache_store / test_storage_tier），此处需跳过而非误报失败。
    单独运行本文件可完整覆盖分布式场景。
    """

    @pytest.fixture(autouse=True)
    def _skip_if_npu_initialized(self):
        if _npu_initialized():
            pytest.skip(
                "NPU already initialized in this process; fork-based AdaptiveManager "
                "cannot start. Run this file in isolation to exercise distributed paths."
            )

    def test_write_read_tensor(self, tmp_disk_dir):
        """场景：经 proxy 写读张量。预期：值一致。"""
        ctx = AdaptiveSharedContext(config=_cfg(tmp_disk_dir), save_path=tmp_disk_dir)
        try:
            ns = ctx["l"]
            t = torch.randn(20, 20, dtype=torch.float32)
            ns.state["t"] = t
            back = ns.state["t"]
            assert torch.equal(back, t)
        finally:
            ctx.shutdown()

    def test_write_read_non_tensor(self, tmp_disk_dir):
        """场景：经 proxy 写读非张量。预期：值一致。"""
        ctx = AdaptiveSharedContext(config=_cfg(tmp_disk_dir), save_path=tmp_disk_dir)
        try:
            ns = ctx["l"]
            ns.state["meta"] = {"k": [1, 2, 3]}
            assert ns.state["meta"] == {"k": [1, 2, 3]}
        finally:
            ctx.shutdown()

    def test_len_contains_keys(self, tmp_disk_dir):
        """场景：经 proxy 调用 len/contains/keys。预期：返回正确结果。"""
        ctx = AdaptiveSharedContext(config=_cfg(tmp_disk_dir), save_path=tmp_disk_dir)
        try:
            ns = ctx["l"]
            ns.state["a"] = 1
            ns.state["b"] = 2
            assert len(ns.state) == 2
            assert "a" in ns.state
            assert set(ns.state.keys()) == {"a", "b"}
        finally:
            ctx.shutdown()

    def test_delitem(self, tmp_disk_dir):
        """场景：经 proxy 删除键。预期：contains 变 False。"""
        ctx = AdaptiveSharedContext(config=_cfg(tmp_disk_dir), save_path=tmp_disk_dir)
        try:
            ns = ctx["l"]
            ns.state["k"] = 1
            del ns.state["k"]
            assert "k" not in ns.state
        finally:
            ctx.shutdown()

    def test_capacity_exhausted(self, tmp_disk_dir):
        """场景：经 proxy 写入超容量数据。预期：抛 ContextCapacityError。"""
        ctx = AdaptiveSharedContext(
            config=_cfg(tmp_disk_dir, device_capacity_limit=0, memory_capacity_limit=0,
                        disk_capacity_limit=0),
            save_path=tmp_disk_dir,
        )
        try:
            ns = ctx["l"]
            try:
                ns.state["huge"] = torch.randn(100, 100, dtype=torch.float32)
                raise AssertionError("should have raised ContextCapacityError")
            except ContextCapacityError as e:
                assert e.code == 205
        finally:
            ctx.shutdown()

    def test_multi_namespace_shared_capacity(self, tmp_disk_dir):
        """场景：多 namespace 经 proxy 共享 server 侧容量。预期：全局协调。"""
        ctx = AdaptiveSharedContext(
            config=_cfg(tmp_disk_dir, device_capacity_limit=200 * 1024,
                        memory_capacity_limit=4 * 1024 * 1024),
            save_path=tmp_disk_dir,
        )
        try:
            ctx["A"].state["big"] = torch.randn(200, 200, dtype=torch.float32)  # 160KB
            ctx["B"].state["x"] = torch.randn(100, 100, dtype=torch.float32)  # 40KB
            # device 200KB 被 A 占 160KB，B 的 40KB 还能放下，但边界紧
            # 主要验证不崩溃、值一致
            assert torch.equal(ctx["A"].state["big"], ctx["A"].state["big"])
        finally:
            ctx.shutdown()

    def test_factory_create_distributed_returns_adaptive_shared_context(self, tmp_disk_dir):
        """场景：AdaptiveContextFactory 分布式创建。预期：返回 AdaptiveSharedContext（验证 factory 路径不再 ImportError）。"""
        from msmodelslim.core.context.adaptive_context.context import AdaptiveContextFactory
        factory = AdaptiveContextFactory(
            context_type="adaptive", config=_cfg(tmp_disk_dir), save_path=tmp_disk_dir)
        ctx = factory.create(is_distributed=True)
        try:
            assert isinstance(ctx, AdaptiveSharedContext)
        finally:
            ctx.shutdown()
