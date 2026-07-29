#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""多卡测试 worker 函数（独立模块，供 mp.spawn pickle）。"""

import os


def distributed_worker(
    rank,
    world_size,
    device_indices,
    result_queue,
    server_address,
    global_lock,
    global_memory_used,
    global_disk_used,
    seq_len,
    device_cap,
    memory_cap,
    disk_cap,
    disk_dir,
    expected,
    master_port,
):
    import torch
    import torch.distributed as dist
    from msmodelslim.core.context.adaptive_context.context import AdaptiveSharedContext
    from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
    from msmodelslim.core.context import ContextManager

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = master_port
    os.environ["HCCL_CONNECT_TIMEOUT"] = "120"

    actual_device = "npu:%d" % device_indices[rank]
    torch.npu.set_device(device_indices[rank])  # 用实际卡号，非 rank
    print("[rank%d] device set to %s" % (rank, actual_device), flush=True)

    dist.init_process_group(
        backend="hccl",
        init_method="env://",
        world_size=world_size,
        rank=rank,
    )
    print("[rank%d] hccl init done" % rank, flush=True)

    try:
        HIDDEN = 128
        DTYPE = torch.float32
        NUM_LAYERS = 8
        model = torch.nn.Sequential(
            *[torch.nn.Linear(HIDDEN, HIDDEN, dtype=DTYPE, device=actual_device) for _ in range(NUM_LAYERS)]
        )
        x = torch.randn(seq_len, HIDDEN, dtype=DTYPE, device=actual_device)

        cfg = AdaptiveConfig(
            device_capacity_limit=device_cap,
            memory_capacity_limit=memory_cap,
            disk_capacity_limit=disk_cap,
            disk_cache_dir=disk_dir,
            state_promote_on_read=True,
        )
        ctx = AdaptiveSharedContext(
            config=cfg,
            save_path=disk_dir,
            server_address=server_address,
            global_lock=global_lock,
            global_memory_used=global_memory_used,
            global_disk_used=global_disk_used,
            device_indices=device_indices,
        )
        from msmodelslim.core.context.adaptive_context.capacity_monitor import DEVICE_TIER

        _bound = ctx._tiers[DEVICE_TIER].device
        print(
            "[rank%d] ctx created (client mode), device bound=%s (expected npu:%d)"
            % (rank, _bound, device_indices[rank]),
            flush=True,
        )

        tiers_used = set()
        error = None
        try:
            with ContextManager(ctx):
                for i in range(NUM_LAYERS):
                    act = model[i](x).detach()
                    ctx["layer_%d" % i].state["act"] = act
                    tier = ctx["layer_%d" % i].state._index["act"][0]
                    tiers_used.add(tier)
            print("[rank%d] write done, tiers=%s" % (rank, tiers_used), flush=True)
        except Exception as e:
            error = "%s: %s" % (type(e).__name__, e)
            print("[rank%d] error: %s" % (rank, error), flush=True)

        global_stats = None
        try:
            global_stats = ctx._monitor.get_global_stats()
        except Exception:
            pass

        result_queue.put(
            {
                "rank": rank,
                "device": actual_device,
                "tiers_used": tiers_used,
                "error": error,
                "global_stats": global_stats,
                "expected": expected,
            }
        )
    finally:
        dist.destroy_process_group()
        print("[rank%d] done" % rank, flush=True)
