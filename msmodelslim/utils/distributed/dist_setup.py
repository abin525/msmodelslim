#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import os
import socket
from typing import Optional, Set

import torch
import torch.distributed as dist

from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.exception import SchemaValidateError, EnvError

# 每 rank 默认独占的 CPU 核数（可用环境变量 MSMODELSLIM_CORES_PER_RANK 覆盖）
# 192 核 / 4 rank → 48；256 核 / 4 rank → 64
_DEFAULT_CORES_PER_RANK = 48


def apply_rank_cpu_affinity(rank: int, cores_per_rank: Optional[int] = None) -> None:
    """
    为当前进程绑定互不重叠的 CPU 核：rank i → [i*N, (i+1)*N)。

    HCCL / 容器调度常把子进程钉到 CPU0，需在 init_process_group 之后调用本函数恢复。
    """
    if cores_per_rank is None:
        cores_per_rank = int(os.environ.get("MSMODELSLIM_CORES_PER_RANK", str(_DEFAULT_CORES_PER_RANK)))
    if cores_per_rank <= 0:
        get_logger().warning("Skip CPU affinity: invalid cores_per_rank=%s", cores_per_rank)
        return

    online = os.cpu_count() or 1
    start = rank * cores_per_rank
    end = start + cores_per_rank
    if start >= online:
        get_logger().warning(
            "Skip CPU affinity for rank %s: start=%s >= online_cpus=%s "
            "(need %s ranks * %s cores)",
            rank, start, online, rank + 1, cores_per_rank,
        )
        return
    if end > online:
        get_logger().warning(
            "Rank %s CPU range [%s, %s) exceeds online_cpus=%s; clamping to [%s, %s)",
            rank, start, end, online, start, online,
        )
        end = online

    cpus = set(range(start, end))
    try:
        os.sched_setaffinity(0, cpus)
    except OSError as e:
        get_logger().warning("Failed to set CPU affinity for rank %s to [%s, %s): %s", rank, start, end, e)
        return

    # 与绑核范围对齐，避免 OMP 开出超出亲和性的线程
    n_threads = len(cpus)
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    try:
        torch.set_num_threads(n_threads)
    except Exception:
        pass

    actual = sorted(os.sched_getaffinity(0))
    get_logger().info(
        "Rank %s CPU affinity set to %s cores: %s-%s (requested [%s, %s))",
        rank, len(actual), actual[0], actual[-1], start, end,
    )

    # HCCL / 调度器可能再次把进程钉回单核，后台定期恢复
    def _affinity_watchdog(target: Set[int], label: int) -> None:
        import time
        import threading
        while True:
            time.sleep(15)
            try:
                cur = os.sched_getaffinity(0)
                if cur != target:
                    os.sched_setaffinity(0, target)
                    get_logger().warning(
                        "Rank %s CPU affinity restored (%s cores -> %s cores)",
                        label, len(cur), len(target),
                    )
            except Exception:
                return

    try:
        import threading
        threading.Thread(
            target=_affinity_watchdog, args=(cpus, rank), daemon=True, name=f"cpu-aff-r{rank}"
        ).start()
    except Exception:
        pass



def find_free_port(start_port=29500, max_attempts=100):
    """
    查找可用的端口
    
    Args:
        start_port: 起始端口号（必须 >= 1024，避免特权端口）
        max_attempts: 最大尝试次数
        
    Returns:
        可用的端口号(整数)
        
    Raises:
        SchemaValidateError: 如果 start_port 小于 1024 或大于 65535
        EnvError: 如果无法找到可用端口
    """
    # 安全检查：限制端口范围
    if start_port < 1024:
        raise SchemaValidateError(f"start_port must be >= 1024 (got {start_port})")
    if start_port > 65535:
        raise SchemaValidateError(f"start_port must be <= 65535 (got {start_port})")
    
    # 确保不超过最大端口号
    end_port = min(start_port + max_attempts, 65536)
    
    for port in range(start_port, end_port):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                # 安全：SO_REUSEADDR 应在 bind 之前设置
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                # 安全：只绑定到 localhost，不暴露在所有网络接口
                s.bind(('127.0.0.1', port))
                return port
        except OSError as e:
            # Port is already in use or cannot be bound, try next port
            get_logger().debug(f"Port {port} is not available: {e}, trying next port")
            continue
    
    # 安全：错误消息不暴露具体端口范围细节
    raise EnvError(f"Cannot find a free port (searched {max_attempts} ports starting from {start_port})")


def setup_distributed(rank, world_size, backend, master_port=None, device_index=None):
    """
    设置分布式环境
    
    Args:
        rank: 进程组中的rank（用于进程组通信）
        world_size: 进程组大小
        backend: 分布式后端 ('hccl' 或 'nccl')
        master_port: 主节点端口。如果为None，会自动查找可用端口（推荐用法）
                     如果指定端口，会尝试使用该端口，失败则自动查找可用端口
                     端口必须 >= 1024（避免特权端口）且 <= 65535
        device_index: 实际设备索引。如果为None，则使用rank作为设备索引（向后兼容）
    """
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(master_port)
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    
    # 确定实际使用的设备索引
    actual_device_idx = device_index if device_index is not None else rank
    
    # 初始化设备
    if backend == 'hccl':
        # when reboot, use torch.npu.init() to init hccl
        torch.npu.set_device(f"npu:{actual_device_idx}")
    else:
        torch.cuda.set_device(actual_device_idx)
    
    # 初始化进程组
    dist.init_process_group(
        backend=backend,
        world_size=world_size,
        rank=rank
    )

    # HCCL 初始化常把亲和性钉到单核，之后再按 rank 绑核（默认每 rank 64 核）
    apply_rank_cpu_affinity(rank)
