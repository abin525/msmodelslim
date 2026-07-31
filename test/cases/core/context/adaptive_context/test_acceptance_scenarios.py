#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""上下文容量自适应拓展 - 端到端验收场景测试。

对齐设计说明书 5.3 节 8 个验收场景：通过激活值采集 Processor 将 64 层激活写入
AdaptiveContext，验证多级缓存在不同序列长度/容量配置下的下放与容量耗尽行为。

单卡场景（s1-s4）严格按真实规格：Qwen3-32B（64 层、hidden=5120、bf16）+ 默认容量
500M/5G/20G，序列长度 200/2k/20k/50k token。其中 s4 设计为 40k token，但二进制容量
（500M=524288000、5G=5368709120、20G=21474836480，总和约 25.49GB）下，40k token 总激活
约 24.4GB 未超容；故 s4 采用 50k token（约 30.5GB）以稳定触发容量不足异常。

四卡场景（s5-s8）暂用缩放规格（hidden=512、200KB/2MB/20MB）单进程模拟，待真实 4 卡
环境（npu:1 修复）就绪后改为真实多卡。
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

# 单卡真实规格（Qwen3-32B：64 层 hidden=5120 bf16，默认容量 500M/5G/20G）。
REAL_HIDDEN = 5120
REAL_DEVICE = 500 * MB  # 500M（二进制 524288000B）
REAL_MEMORY = 5 * 1024 * MB  # 5G
REAL_DISK = 20 * 1024 * MB  # 20G

# 四卡缩放规格（单进程模拟，待真实 4 卡环境就绪后改真实）。
PER_CARD_DEVICE = 200 * KB
PER_CARD_MEMORY = 2 * MB
PER_CARD_DISK = 20 * MB

NUM_LAYERS = 64
HIDDEN = 512  # 四卡缩放场景用
DTYPE = torch.bfloat16  # 每层激活 = seq_len * hidden * 2 字节


class _FakeModel(nn.Module):
    """64 层堆叠 Linear，用于驱动激活值采集。"""

    def __init__(self, num_layers, hidden):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden, dtype=DTYPE) for _ in range(num_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# (id, 标签, seq_len, device_cap, memory_cap, disk_cap, 预期, hidden)
SCENARIOS = [
    # 单卡：真实规格（hidden=5120，默认容量 500M/5G/20G）
    ("s1", "单卡-200token-无下放", 200, REAL_DEVICE, REAL_MEMORY, REAL_DISK, "no_spill", REAL_HIDDEN),
    ("s2", "单卡-2ktoken-下放内存", 2000, REAL_DEVICE, REAL_MEMORY, REAL_DISK, "spill_memory", REAL_HIDDEN),
    ("s3", "单卡-20ktoken-下放硬盘", 20000, REAL_DEVICE, REAL_MEMORY, REAL_DISK, "spill_disk", REAL_HIDDEN),
    ("s4", "单卡-50ktoken-容量不足", 50000, REAL_DEVICE, REAL_MEMORY, REAL_DISK, "capacity_error", REAL_HIDDEN),
    # 四卡：缩放规格（hidden=512，200KB/2MB/20MB）单进程模拟
    ("s5", "四卡-20token-无下放", 2, PER_CARD_DEVICE, PER_CARD_MEMORY, PER_CARD_DISK, "no_spill", HIDDEN),
    ("s6", "四卡-200token-下放内存", 20, PER_CARD_DEVICE, PER_CARD_MEMORY, PER_CARD_DISK, "spill_memory", HIDDEN),
    ("s7", "四卡-2ktoken-下放硬盘", 200, PER_CARD_DEVICE, PER_CARD_MEMORY, PER_CARD_DISK, "spill_disk", HIDDEN),
    ("s8", "四卡-20ktoken-容量不足", 2000, PER_CARD_DEVICE, PER_CARD_MEMORY, PER_CARD_DISK, "capacity_error", HIDDEN),
]


def _tier_of(ctx, layer_name):
    """返回某层激活当前所在 tier。"""
    return ctx[layer_name].state._index["act"][0]


def _run_scenario(tmp_disk_dir, seq_len, device_cap, memory_cap, disk_cap, hidden=HIDDEN):
    """执行一次激活值采集，返回 (ctx, collected_layers) 或抛出 ContextCapacityError。"""
    model = _FakeModel(NUM_LAYERS, hidden).npu()
    x = torch.randn(seq_len, hidden, dtype=DTYPE, device="npu:0")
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
    "sid, label, seq_len, device_cap, memory_cap, disk_cap, expected, hidden",
    SCENARIOS,
    ids=[s[0] for s in SCENARIOS],
)
@npu_required
@linux_required
class TestAcceptanceScenarios:
    """8 个验收场景：验证 device→memory→disk 下放与容量耗尽。"""

    def test_scenario(self, tmp_disk_dir, sid, label, seq_len, device_cap, memory_cap, disk_cap, expected, hidden):
        per_layer = seq_len * hidden * 2  # bf16
        total = per_layer * NUM_LAYERS
        capacity = device_cap + memory_cap + disk_cap

        if expected == "capacity_error":
            # 预期：总量超过三级总和，postprocess 抛 ContextCapacityError
            assert total > capacity, f"[{sid}] 场景构造错误：期望容量不足，但 total={total} <= capacity={capacity}"
            with pytest.raises(ContextCapacityError):
                _run_scenario(tmp_disk_dir, seq_len, device_cap, memory_cap, disk_cap, hidden=hidden)
            return

        # 非异常场景：总量必须不超过三级总和
        assert total <= capacity, f"[{sid}] 场景构造错误：期望可容纳，但 total={total} > capacity={capacity}"
        ctx, collected = _run_scenario(tmp_disk_dir, seq_len, device_cap, memory_cap, disk_cap, hidden=hidden)

        assert len(collected) == NUM_LAYERS, f"[{sid}] 采集层数 {len(collected)} != {NUM_LAYERS}"
        tiers_used = {_tier_of(ctx, name) for name in collected}

        if expected == "no_spill":
            assert tiers_used == {DEVICE_TIER}, f"[{sid}] {label} 预期全部在 device，实际 tiers={tiers_used}"
        elif expected == "spill_memory":
            assert MEMORY_TIER in tiers_used and DISK_TIER not in tiers_used, (
                f"[{sid}] {label} 预期下放内存且不下放硬盘，实际 tiers={tiers_used}"
            )
            assert DEVICE_TIER in tiers_used, f"[{sid}] {label} 预期部分仍在 device，实际 tiers={tiers_used}"
        elif expected == "spill_disk":
            assert DISK_TIER in tiers_used, f"[{sid}] {label} 预期下放硬盘，实际 tiers={tiers_used}"
        else:
            pytest.fail(f"[{sid}] 未知预期值: {expected}")
