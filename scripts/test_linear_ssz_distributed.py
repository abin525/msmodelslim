#!/usr/bin/env python3
"""实测：LinearQuantProcessor 对共享 + data-free(SSZ) 权重的多 rank 分片与广播同步。

用法（仓库根目录）:
  MASTER_ADDR=127.0.0.1 MASTER_PORT=29501 torchrun --nproc_per_node=2 scripts/test_linear_ssz_distributed.py

NPU + HCCL 双进程实测见 scripts/test_linear_ssz_distributed_hccl.py。
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.nn as nn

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


def main():
    dist.init_process_group(backend="gloo", init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    torch.manual_seed(42)
    model = Toy()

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

    # 两路 Linear：owner 按 idx % world_size；两卡时 rank0 算 lin1，rank1 算 lin2
    from msmodelslim.core.quantizer.linear import LinearQuantizer

    for name in ("lin1", "lin2"):
        lq = model.get_submodule(name)
        assert isinstance(lq, LinearQuantizer)
        wq = lq.weight_quantizer
        assert wq.is_quantized, f"{name}: weight quantizer should be materialized on all ranks"
        assert wq.w_q_param is not None

    s1 = get_ext_scale(model.get_submodule("lin1").weight_quantizer.w_q_param).detach().cpu()
    s2 = get_ext_scale(model.get_submodule("lin2").weight_quantizer.w_q_param).detach().cpu()

    gathered = [torch.zeros_like(s1) for _ in range(world_size)]
    dist.all_gather(gathered, s1.to(torch.float32))
    if rank == 0:
        for i in range(1, world_size):
            d = (gathered[0] - gathered[i]).abs().max().item()
            assert d < 1e-5, f"lin1 scale mismatch rank0 vs rank{i}: max_diff={d}"
        print(f"[OK] lin1 scale consistent across {world_size} ranks (max diff < 1e-5)")

    gathered2 = [torch.zeros_like(s2) for _ in range(world_size)]
    dist.all_gather(gathered2, s2.to(torch.float32))
    if rank == 0:
        for i in range(1, world_size):
            d = (gathered2[0] - gathered2[i]).abs().max().item()
            assert d < 1e-5, f"lin2 scale mismatch rank0 vs rank{i}: max_diff={d}"
        print(f"[OK] lin2 scale consistent across {world_size} ranks (max diff < 1e-5)")
        print("LinearQuantProcessor shared SSZ broadcast: PASSED")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
