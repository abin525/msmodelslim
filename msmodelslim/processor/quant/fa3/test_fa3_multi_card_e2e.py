#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
FA3QuantProcessor 多卡端到端测试

测试内容：
1. 单元测试：_sync_qparam_across_ranks, RecallWindowObserver.set_min_max
2. 单卡测试：完整流程 preprocess → calibration → postprocess
3. 多卡测试：使用 fork 代替 spawn 避免分布式初始化问题
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.distributed as dist
import multiprocessing as mp

sys.path.insert(0, '/home/openmind/msmodelslim')

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.quant.fa3 import (
    FA3QuantProcessor,
    FA3QuantProcessorConfig,
    FA3QuantAdapterInterface,
    FA3QuantPlaceHolder,
)
from msmodelslim.processor.quant.fa3.processor import _FA3PerHeadObserver, _sync_qparam_across_ranks
from msmodelslim.core.observer.recall_window import RecallWindowObserver, RecallWindowObserverConfig


class SimpleAttention(nn.Module):
    """简化的 Attention 模块"""

    def __init__(self, hidden_size=64, num_heads=4, head_dim=16):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, attention_mask=None):
        B, S, H = x.shape
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if attention_mask is not None:
            scores = scores + attention_mask
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, S, H)
        return self.o_proj(out)


class MockModel(nn.Module):
    """Mock Transformer 模型"""

    def __init__(self, hidden_size=64, num_heads=4, num_layers=2):
        super().__init__()
        self.embed = nn.Embedding(1000, hidden_size)
        self.layers = nn.ModuleList([
            SimpleAttention(hidden_size, num_heads) for _ in range(num_layers)
        ])
        self.lm_head = nn.Linear(hidden_size, 1000)

    def forward(self, input_ids, attention_mask=None):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x, attention_mask)
        return self.lm_head(x)

    def set_submodule(self, name, module):
        """设置子模块，正确处理路径"""
        parts = name.split('.')
        if len(parts) == 1:
            # 直接子模块，如 "embed", "lm_head", "layer"
            if parts[0] in self._modules:
                self._modules[parts[0]] = module
        elif len(parts) == 2:
            # layer.q_proj - parts[0] = 'layer', parts[1] = 'q_proj'
            parent = getattr(self, parts[0])
            parent._modules[parts[1]] = module
        elif len(parts) == 3:
            # layers.0.q_proj - parts[0] = 'layers', parts[1] = '0', parts[2] = 'q_proj'
            layer = self.layers[int(parts[1])]
            layer._modules[parts[2]] = module


class TestFA3Adapter(FA3QuantAdapterInterface):
    """测试用 FA3 适配器"""

    def inject_fa3_placeholders(self, root_name, root_module, should_inject):
        for name, submodule in root_module.named_modules():
            if isinstance(submodule, nn.Linear):
                full_name = f"{root_name}.{name}" if root_name else name
                if should_inject(full_name):
                    root_module.set_submodule(name, FA3QuantPlaceHolder(ratio=1.0))


def test_unit_sync_qparam():
    """单元测试：_sync_qparam_across_ranks"""
    print("\n=== Test: _sync_qparam_across_ranks ===")

    # 非分布式环境应直接返回原始值
    min_v = torch.tensor([1.0, 2.0])
    max_v = torch.tensor([3.0, 4.0])

    min_sync, max_sync = _sync_qparam_across_ranks(min_v, max_v)

    assert torch.equal(min_sync, min_v), "Non-dist: min should be unchanged"
    assert torch.equal(max_sync, max_v), "Non-dist: max should be unchanged"

    print("  PASSED: non-dist returns original values")


def test_unit_recall_window():
    """单元测试：RecallWindowObserver.set_min_max"""
    print("\n=== Test: RecallWindowObserver.set_min_max ===")

    config = RecallWindowObserverConfig(ratio=1.0, dim=-1, keepdim=True)
    observer = RecallWindowObserver(config)

    min_v = torch.tensor([0.5, 1.0])
    max_v = torch.tensor([3.0, 4.0])

    observer.set_min_max(min_v, max_v)

    assert torch.equal(observer.get_min(), min_v), "min should be set"
    assert torch.equal(observer.get_max(), max_v), "max should be set"

    print("  PASSED: set_min_max works correctly")


def test_single_card_flow():
    """单卡测试：完整流程"""
    print("\n=== Test: Single Card Flow ===")

    device = torch.device('cpu')  # 使用 CPU 避免 NPU 依赖
    model = MockModel(hidden_size=64, num_heads=4, num_layers=2)
    model.to(device)

    config = FA3QuantProcessorConfig()
    adapter = TestFA3Adapter()
    processor = FA3QuantProcessor(model, config, adapter)

    # 验证 support_distributed
    assert processor.support_distributed() is True, "support_distributed should return True"
    print("  support_distributed() = True")

    # preprocess
    request = BatchProcessRequest(name='', module=model, datas=None, outputs=None)
    processor.preprocess(request)
    print("  preprocess done")

    # 验证 observer 已替换占位符
    observer_count = 0
    for name, submodule in model.named_modules():
        if isinstance(submodule, _FA3PerHeadObserver):
            observer_count += 1
            assert submodule._dist_helper is None, "dist_helper should be None in non-dist mode"
            assert submodule._name == name, "name should match"
    print(f"  Found {observer_count} observers")

    # 模拟校准数据前向传播
    with torch.no_grad():
        calib_input = torch.randint(0, 1000, (2, 16))  # (B, S)
        calib_output = model(calib_input)
    print("  Calibration forward done")

    # postprocess
    processor.postprocess(request)
    print("  postprocess done")

    print("  PASSED: single card flow complete")


def run_distributed_worker(rank, world_size, port, result_queue):
    """分布式 worker 进程"""
    try:
        # 设置环境
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = str(port)
        os.environ['WORLD_SIZE'] = str(world_size)
        os.environ['RANK'] = str(rank)

        # 初始化分布式
        if torch.npu.is_available():
            torch.npu.set_device(rank)
            dist.init_process_group("hccl", rank=rank, world_size=world_size)
        else:
            dist.init_process_group("gloo", rank=rank, world_size=world_size)

        # 创建模型
        model = MockModel(hidden_size=64, num_heads=4, num_layers=2)
        if torch.npu.is_available():
            model = model.npu()

        # 创建配置和处理器
        config = FA3QuantProcessorConfig()
        adapter = TestFA3Adapter()
        processor = FA3QuantProcessor(model, config, adapter)

        # 验证 support_distributed
        assert processor.support_distributed() is True

        # preprocess
        request = BatchProcessRequest(name='', module=model, datas=None, outputs=None)
        processor.preprocess(request)

        # 验证 dist_helper
        assert processor.dist_helper is not None, "dist_helper should be initialized"

        # 验证 observer 有 dist_helper
        for name, submodule in model.named_modules():
            if isinstance(submodule, _FA3PerHeadObserver):
                assert submodule._dist_helper is not None

        # 校准前向传播
        if torch.npu.is_available():
            with torch.no_grad():
                calib_input = torch.randint(0, 1000, (2, 16)).npu()
                _ = model(calib_input)

        # postprocess
        processor.postprocess(request)

        # 清理
        if dist.is_initialized():
            dist.destroy_process_group()

        result_queue.put(('success', rank))
        return True

    except Exception as e:
        result_queue.put(('error', rank, str(e)))
        import traceback
        traceback.print_exc()
        return False


def test_distributed_multi_card():
    """多卡测试"""
    print("\n=== Test: Multi-Card Distributed ===")

    world_size = 2
    port = 29500 + (os.getpid() % 1000)  # 随机端口避免冲突

    ctx = mp.get_context('fork')  # 使用 fork 替代 spawn
    result_queue = ctx.Queue()
    processes = []

    print(f"  Starting {world_size} processes on port {port}...")

    for rank in range(world_size):
        p = ctx.Process(target=run_distributed_worker, args=(rank, world_size, port, result_queue))
        p.start()
        processes.append(p)

    for p in processes:
        p.join(timeout=120)
        if p.is_alive():
            p.terminate()
            p.join()
            print(f"  WARNING: Process {p.pid} timed out")
            return False

    # 检查结果
    errors = []
    successes = 0
    while not result_queue.empty():
        result = result_queue.get()
        if result[0] == 'success':
            successes += 1
            print(f"  Rank {result[1]} completed successfully")
        elif result[0] == 'error':
            errors.append(f"Rank {result[1]}: {result[2]}")
            print(f"  Rank {result[1]} ERROR: {result[2]}")

    if errors:
        print(f"  FAILED: {len(errors)} errors occurred")
        return False

    if successes == world_size:
        print(f"  PASSED: All {world_size} cards completed successfully")
        return True

    print(f"  PARTIAL: {successes}/{world_size} completed")
    return False


def main():
    print("\n" + "="*60)
    print("FA3QuantProcessor Multi-Card E2E Test Suite")
    print("="*60)

    all_passed = True

    # 单元测试
    print("\n--- Unit Tests ---")
    try:
        test_unit_sync_qparam()
    except Exception as e:
        print(f"  FAILED: test_unit_sync_qparam: {e}")
        all_passed = False

    try:
        test_unit_recall_window()
    except Exception as e:
        print(f"  FAILED: test_unit_recall_window: {e}")
        all_passed = False

    # 单卡测试
    print("\n--- Single Card Test ---")
    try:
        test_single_card_flow()
    except Exception as e:
        print(f"  FAILED: test_single_card_flow: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False

    # 多卡测试
    print("\n--- Multi-Card Test ---")
    try:
        success = test_distributed_multi_card()
        if not success:
            all_passed = False
    except Exception as e:
        print(f"  FAILED: test_distributed_multi_card: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False

    # 总结
    print("\n" + "="*60)
    if all_passed:
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED!")
    print("="*60 + "\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
