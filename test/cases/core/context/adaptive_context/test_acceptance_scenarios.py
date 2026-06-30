#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""上下文容量自适应拓展 - 端到端验收场景测试。

对齐设计说明书 5.3 节 8 个验收场景：通过激活值采集 Processor 将 64 层激活写入
AdaptiveContext，验证多级缓存在不同序列长度/容量配置下的下放与容量耗尽行为。

为兼顾测试速度，容量与序列长度按统一比例从真实规格（Qwen3-32B：64 层、hidden=5120、
bf16；默认容量 500M/5G/20G，四卡每卡 50M/500M/5G）缩放，但保持各场景的"总量/容量"
比值与下放判据不变。下放判据由三级容量水位决定，与绝对规模无关。
"""

import sys

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.context import ContextManager
from msmodelslim.core.context.adaptive_context.capacity_monitor import (
    DEVICE_TIER,
    DISK_TIER,
    MEMORY_TIER,
)
from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.core.context.adaptive_context.context import AdaptiveContext
from msmodelslim.processor.analysis.activation_collector.processor import (
    ActivationCollectorProcessor,
    ActivationCollectorProcessorConfig,
)
from msmodelslim.utils.exception import ContextCapacityError

try:
    import torch_npu  # noqa: F401
    _HAS_NPU = torch.npu.is_available()
except Exception:  # pylint: disable=broad-except
    _HAS_NPU = False

npu_required = pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
linux_required = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux")

KB = 1024
MB = 1024 * 1024

# 缩放后的容量规格（与真实场景保持同比例）。
# 单卡"默认": 2MB/8MB/32MB  (真实 500M/5G/20G)
# 四卡"每卡": 200KB/2MB/20MB (真实 50M/500M/5G)
DEFAULT_DEVICE = 2 * MB
DEFAULT_MEMORY = 8 * MB
DEFAULT_DISK = 32 * MB
PER_CARD_DEVICE = 200 * KB
PER_CARD_MEMORY = 2 * MB
PER_CARD_DISK = 20 * MB

NUM_LAYERS = 64
HIDDEN = 512
DTYPE = torch.bfloat16  # 每层激活 = seq_len * HIDDEN * 2 字节


class _FakeModel(nn.Module):
    """64 层堆叠 Linear，用于驱动激活值采集。"""

    def __init__(self, num_layers, hidden):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden, dtype=DTYPE) for _ in range(num_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# (id, 标签, seq_len, device_cap, memory_cap, disk_cap, 预期)
SCENARIOS = [
    ("s1", "单卡-200token-无下放", 16, DEFAULT_DEVICE, DEFAULT_MEMORY, DEFAULT_DISK, "no_spill"),
    ("s2", "单卡-2ktoken-下放内存", 80, DEFAULT_DEVICE, DEFAULT_MEMORY, DEFAULT_DISK, "spill_memory"),
    ("s3", "单卡-20ktoken-下放硬盘", 320, DEFAULT_DEVICE, DEFAULT_MEMORY, DEFAULT_DISK, "spill_disk"),
    ("s4", "单卡-40ktoken-容量不足", 800, DEFAULT_DEVICE, DEFAULT_MEMORY, DEFAULT_DISK, "capacity_error"),
    ("s5", "四卡-20token-无下放", 2, PER_CARD_DEVICE, PER_CARD_MEMORY, PER_CARD_DISK, "no_spill"),
    ("s6", "四卡-200token-下放内存", 20, PER_CARD_DEVICE, PER_CARD_MEMORY, PER_CARD_DISK, "spill_memory"),
    ("s7", "四卡-2ktoken-下放硬盘", 200, PER_CARD_DEVICE, PER_CARD_MEMORY, PER_CARD_DISK, "spill_disk"),
    ("s8", "四卡-20ktoken-容量不足", 2000, PER_CARD_DEVICE, PER_CARD_MEMORY, PER_CARD_DISK, "capacity_error"),
]


def _tier_of(ctx, layer_name):
    """返回某层激活当前所在 tier。"""
    return ctx[layer_name].state._index["act"][0]


def _run_scenario(tmp_disk_dir, seq_len, device_cap, memory_cap, disk_cap):
    """执行一次激活值采集，返回 (ctx, collected_layers) 或抛出 ContextCapacityError。"""
    model = _FakeModel(NUM_LAYERS, HIDDEN).npu()
    x = torch.randn(seq_len, HIDDEN, dtype=DTYPE, device="npu:0")
    cfg = AdaptiveConfig(
        device_capacity_limit=device_cap,
        memory_capacity_limit=memory_cap,
        disk_capacity_limit=disk_cap,
        disk_cache_dir=tmp_disk_dir,
        state_promote_on_read=True,
    )
    ctx = AdaptiveContext(config=cfg)
    with ContextManager(ctx):
        processor = ActivationCollectorProcessor(model, ActivationCollectorProcessorConfig())
        request = BatchProcessRequest(module=model, name="model", datas=[((x,), {})])
        processor.pre_run()
        processor.preprocess(request)
        processor.process(request)
        processor.postprocess(request)  # 容量不足时在此抛出 ContextCapacityError
        processor.post_run()
        return ctx, processor.get_collected_layers()


@pytest.mark.parametrize(
    "sid, label, seq_len, device_cap, memory_cap, disk_cap, expected",
    SCENARIOS,
    ids=[s[0] for s in SCENARIOS],
)
@npu_required
@linux_required
class TestAcceptanceScenarios:
    """8 个验收场景：验证 device→memory→disk 下放与容量耗尽。"""

    def test_scenario(self, tmp_disk_dir, sid, label, seq_len, device_cap, memory_cap, disk_cap, expected):
        per_layer = seq_len * HIDDEN * 2  # bf16
        total = per_layer * NUM_LAYERS
        capacity = device_cap + memory_cap + disk_cap

        if expected == "capacity_error":
            # 预期：总量超过三级总和，postprocess 抛 ContextCapacityError
            assert total > capacity, (
                f"[{sid}] 场景构造错误：期望容量不足，但 total={total} <= capacity={capacity}"
            )
            with pytest.raises(ContextCapacityError):
                _run_scenario(tmp_disk_dir, seq_len, device_cap, memory_cap, disk_cap)
            return

        # 非异常场景：总量必须不超过三级总和
        assert total <= capacity, (
            f"[{sid}] 场景构造错误：期望可容纳，但 total={total} > capacity={capacity}"
        )
        ctx, collected = _run_scenario(tmp_disk_dir, seq_len, device_cap, memory_cap, disk_cap)

        assert len(collected) == NUM_LAYERS, f"[{sid}] 采集层数 {len(collected)} != {NUM_LAYERS}"
        tiers_used = {_tier_of(ctx, name) for name in collected}

        if expected == "no_spill":
            assert tiers_used == {DEVICE_TIER}, (
                f"[{sid}] {label} 预期全部在 device，实际 tiers={tiers_used}"
            )
        elif expected == "spill_memory":
            assert MEMORY_TIER in tiers_used and DISK_TIER not in tiers_used, (
                f"[{sid}] {label} 预期下放内存且不下放硬盘，实际 tiers={tiers_used}"
            )
            assert DEVICE_TIER in tiers_used, f"[{sid}] {label} 预期部分仍在 device，实际 tiers={tiers_used}"
        elif expected == "spill_disk":
            assert DISK_TIER in tiers_used, (
                f"[{sid}] {label} 预期下放硬盘，实际 tiers={tiers_used}"
            )
        else:
            pytest.fail(f"[{sid}] 未知预期值: {expected}")
