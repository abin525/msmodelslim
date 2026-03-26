#!/usr/bin/env python3
"""HCCL + 2 进程：验证 LinearQuantProcessor 对共享 + data-free(SSZ) 的分片与纯 tensor broadcast。

依赖：至少 2 张 NPU、已安装 torch_npu；张量与 collective 均在 NPU 上，与一键量化路径一致。

用法（仓库根目录，单机两卡）:
  torchrun --nproc_per_node=2 --master_port=29650 scripts/test_linear_ssz_distributed_hccl.py

若默认 MASTER 端口被占用，可同时指定:
  MASTER_ADDR=127.0.0.1 MASTER_PORT=29651 torchrun --nproc_per_node=2 --master_port=29651 \\
    scripts/test_linear_ssz_distributed_hccl.py
"""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch.nn as nn

try:
    import torch_npu  # noqa: F401 — 注册 torch.npu
except ImportError as e:
    raise SystemExit(
        "需要 Ascend 环境：pip/包中安装 torch_npu，并在至少 2 张 NPU 上运行本脚本。"
    ) from e

# 仓库根在 scripts/..
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import msmodelslim  # noqa: F401, patches

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantizer.impl.ssz import get_ext_scale
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.ir.qal import QDType, QScope
from msmodelslim.processor.quant.linear import LinearProcessorConfig, LinearQuantProcessor


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(8, 4, bias=True)
        self.lin2 = nn.Linear(4, 2, bias=True)


def _local_rank() -> int:
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])
    return int(os.environ.get("RANK", "0"))


def main() -> None:
    local_rank = _local_rank()
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{local_rank}")

    torch.manual_seed(42)
    model = Toy().to(device)

    act_config = QConfig(
        dtype=QDType.FLOAT,
        scope=QScope.PER_TENSOR,
        symmetric=True,
        method="none",
    )
    weight_config = QConfig(
        dtype=QDType.INT8,
        scope=QScope.PER_CHANNEL,
        symmetric=True,
        method="ssz",
    )
    qconfig = LinearQConfig(act=act_config, weight=weight_config)
    cfg = LinearProcessorConfig(qconfig=qconfig, include=["*"])
    proc = LinearQuantProcessor(model, cfg)
    req = BatchProcessRequest(name="", module=model, datas=None)
    proc.preprocess(req)

    from msmodelslim.core.quantizer.linear import LinearQuantizer

    for name in ("lin1", "lin2"):
        lq = model.get_submodule(name)
        assert isinstance(lq, LinearQuantizer)
        wq = lq.weight_quantizer
        assert wq.is_quantized, f"{name}: weight quantizer should be materialized on all ranks"
        assert wq.w_q_param is not None

    s1 = get_ext_scale(model.get_submodule("lin1").weight_quantizer.w_q_param).detach().to(
        torch.float32
    )
    s2 = get_ext_scale(model.get_submodule("lin2").weight_quantizer.w_q_param).detach().to(
        torch.float32
    )

    gathered = [torch.zeros_like(s1) for _ in range(world_size)]
    dist.all_gather(gathered, s1)
    if rank == 0:
        for i in range(1, world_size):
            d = (gathered[0] - gathered[i]).abs().max().item()
            assert d < 1e-5, f"lin1 scale mismatch rank0 vs rank{i}: max_diff={d}"
        print(f"[OK][HCCL] lin1 scale consistent across {world_size} ranks (max diff < 1e-5)")

    gathered2 = [torch.zeros_like(s2) for _ in range(world_size)]
    dist.all_gather(gathered2, s2)
    if rank == 0:
        for i in range(1, world_size):
            d = (gathered2[0] - gathered2[i]).abs().max().item()
            assert d < 1e-5, f"lin2 scale mismatch rank0 vs rank{i}: max_diff={d}"
        print(f"[OK][HCCL] lin2 scale consistent across {world_size} ranks (max diff < 1e-5)")
        print("LinearQuantProcessor shared SSZ broadcast (HCCL): PASSED")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
