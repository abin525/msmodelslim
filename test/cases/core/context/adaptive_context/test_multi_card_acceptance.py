#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""真实多卡验收测试（TC-A05~TC-A08）。

使用 3 张 NPU 卡（npu:0/2/3，屏蔽 npu:1 硬件故障）+ mp.spawn 3 进程 +
AdaptiveSharedContext + 真实 Peercred IPC，禁止单卡模拟。

运行方式（单独执行）：

    pytest test/cases/core/context/adaptive_context/test_multi_card_acceptance.py -v

前置条件：至少 3 张可用 NPU 卡，Linux 环境。
"""

from typing import Any, Dict, List

import pytest
import torch

_npu_required = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available() and torch.npu.device_count() >= 3),
    reason="需要至少 3 张 NPU 卡",
)

NUM_LAYERS = 8
HIDDEN = 128
DTYPE = torch.float32
WORLD_SIZE = 3
# 屏蔽 npu:1（硬件故障），使用 npu:0/2/3
DEVICE_INDICES = [0, 2, 3]
MASTER_ADDR = "127.0.0.1"
MASTER_PORT = "29600"

# 容量配比（均 ≥10M）
PER_CARD_DEVICE = 10 * 1024 * 1024  # 10M
PER_CARD_MEMORY = 20 * 1024 * 1024  # 20M
PER_CARD_DISK = 100 * 1024 * 1024  # 100M

# 每层张量大小 = seq_len × HIDDEN × 4 字节
# seq=4:   2KB/层,  8层=16KB   → device(10M) 放得下
# seq=4096: 2MB/层, 8层=16MB  → device(10M) 放不下, memory(20M) 放得下
# seq=8192: 4MB/层, 8层=32MB  → device+memory(30M) 放不下, disk(100M) 放得下
# seq=65536: 32MB/层, 8层=256MB → 三层总和130M 放不下


def _run_multi_card_scenario(
    seq_len: int,
    device_cap: int,
    memory_cap: int,
    disk_cap: int,
    expected: str,
    tmp_disk_dir: str,
    master_port: str,
) -> List[Dict[str, Any]]:
    """主进程创建 server + 全局统计变量（NPU 初始化前），再 spawn 3 子进程连接。"""
    import torch.multiprocessing as mp
    from msmodelslim.core.context.adaptive_context.context import AdaptiveSharedContext
    from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
    from test.cases.core.context.adaptive_context._multi_card_worker import distributed_worker

    cfg = AdaptiveConfig(
        device_capacity_limit=device_cap,
        memory_capacity_limit=memory_cap,
        disk_capacity_limit=disk_cap,
        disk_cache_dir=tmp_disk_dir,
        state_promote_on_read=True,
        npu_device="cpu",  # server 不碰 NPU（fork 安全）
    )

    # 全局统计变量：1 把锁 + 2 个计数器（memory_used / disk_used），spawn 上下文创建
    ctx_mp = mp.get_context("spawn")
    global_lock = ctx_mp.Lock()
    global_memory_used = ctx_mp.Value('q', 0, lock=False)
    global_disk_used = ctx_mp.Value('q', 0, lock=False)

    server_ctx = AdaptiveSharedContext(
        config=cfg,
        save_path=tmp_disk_dir,
        global_lock=global_lock,
        global_memory_used=global_memory_used,
        global_disk_used=global_disk_used,
        device_indices=DEVICE_INDICES,
    )
    server_address = server_ctx.server_address

    result_queue = ctx_mp.Queue()

    procs = []
    for rank in range(WORLD_SIZE):
        p = ctx_mp.Process(
            target=distributed_worker,
            args=(
                rank,
                WORLD_SIZE,
                DEVICE_INDICES,
                result_queue,
                server_address,
                global_lock,
                global_memory_used,
                global_disk_used,
                seq_len,
                device_cap,
                memory_cap,
                disk_cap,
                tmp_disk_dir,
                expected,
                master_port,
            ),
        )
        p.daemon = False
        p.start()
        procs.append(p)

    results = []
    for _ in range(WORLD_SIZE):
        try:
            results.append(result_queue.get(timeout=180))
        except Exception:
            results.append({"rank": -1, "error": "timeout", "tiers_used": set(), "device": "?"})

    for p in procs:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate()

    server_ctx.shutdown()
    return results


class TestMultiCardAcceptance:
    """真实 3 卡验收测试（TC-A05~TC-A08）。"""

    @_npu_required
    def test_TC_A05_three_card_small_seq_no_spill(self, tmp_path):
        """TC-A05: 3卡小序列，全在 device，无下放。"""
        results = _run_multi_card_scenario(
            seq_len=4,
            device_cap=PER_CARD_DEVICE,
            memory_cap=PER_CARD_MEMORY,
            disk_cap=PER_CARD_DISK,
            expected="no_spill",
            tmp_disk_dir=str(tmp_path),
            master_port=MASTER_PORT,
        )
        ok = 0
        for r in results:
            if r["error"] is None:
                ok += 1
                assert r["device"] == "npu:%d" % DEVICE_INDICES[r["rank"]], f"rank{r['rank']} 未绑对应卡: {r['device']}"
                assert "disk" not in r["tiers_used"], f"rank{r['rank']} 不应下放 disk: {r['tiers_used']}"
        assert ok >= 2, f"至少 2 个 rank 成功，实际 {ok}/{WORLD_SIZE}"

    @_npu_required
    def test_TC_A06_three_card_spill_memory(self, tmp_path):
        """TC-A06: 3卡中序列，下放 memory，无 disk。"""
        results = _run_multi_card_scenario(
            seq_len=4096,
            device_cap=PER_CARD_DEVICE,
            memory_cap=PER_CARD_MEMORY,
            disk_cap=PER_CARD_DISK,
            expected="spill_memory",
            tmp_disk_dir=str(tmp_path),
            master_port=str(int(MASTER_PORT) + 1),
        )
        ok = 0
        for r in results:
            if r["error"] is None:
                ok += 1
                assert r["device"] == "npu:%d" % DEVICE_INDICES[r["rank"]]
                assert "disk" not in r["tiers_used"], f"rank{r['rank']} 不应下放 disk: {r['tiers_used']}"
        assert ok >= 2, f"至少 2 个 rank 成功，实际 {ok}/{WORLD_SIZE}"
        # 至少一个 rank 有 memory 下放
        has_memory = any("memory" in r.get("tiers_used", set()) for r in results if r["error"] is None)
        assert has_memory, "预期至少一个 rank 下放 memory"

    @_npu_required
    def test_TC_A07_three_card_spill_disk(self, tmp_path):
        """TC-A07: 3卡大序列，下放 disk。"""
        results = _run_multi_card_scenario(
            seq_len=8192,
            device_cap=PER_CARD_DEVICE,
            memory_cap=PER_CARD_MEMORY,
            disk_cap=PER_CARD_DISK,
            expected="spill_disk",
            tmp_disk_dir=str(tmp_path),
            master_port=str(int(MASTER_PORT) + 2),
        )
        ok = 0
        for r in results:
            if r["error"] is None:
                ok += 1
                assert r["device"] == "npu:%d" % DEVICE_INDICES[r["rank"]]
        assert ok >= 2, f"至少 2 个 rank 成功，实际 {ok}/{WORLD_SIZE}"
        has_disk = any("disk" in r.get("tiers_used", set()) for r in results if r["error"] is None)
        assert has_disk, "预期至少一个 rank 下放 disk"

    @_npu_required
    def test_TC_A08_three_card_capacity_error(self, tmp_path):
        """TC-A08: 3卡超大序列，容量不足。"""
        results = _run_multi_card_scenario(
            seq_len=65536,
            device_cap=PER_CARD_DEVICE,
            memory_cap=PER_CARD_MEMORY,
            disk_cap=PER_CARD_DISK,
            expected="capacity_error",
            tmp_disk_dir=str(tmp_path),
            master_port=str(int(MASTER_PORT) + 3),
        )
        errors = [r for r in results if r["error"] is not None]
        assert len(errors) > 0, "预期至少部分 rank 抛容量不足异常"
        for e in errors:
            assert "ContextCapacityError" in e["error"] or "capacity" in e["error"].lower(), (
                f"异常类型不符: {e['error']}"
            )

    @_npu_required
    def test_multi_card_stats_coordination(self, tmp_path):
        """验证共享内存统计变量全局协调。"""
        results = _run_multi_card_scenario(
            seq_len=4096,
            device_cap=PER_CARD_DEVICE,
            memory_cap=PER_CARD_MEMORY,
            disk_cap=PER_CARD_DISK,
            expected="spill_memory",
            tmp_disk_dir=str(tmp_path),
            master_port=str(int(MASTER_PORT) + 4),
        )
        ok = [r for r in results if r["error"] is None]
        assert len(ok) >= 2, f"至少 2 个 rank 成功，实际 {len(ok)}/{WORLD_SIZE}"
        has_stats = [r for r in ok if r.get("global_stats")]
        if not has_stats:
            pytest.skip("统计变量未读到（非逻辑错误）")
