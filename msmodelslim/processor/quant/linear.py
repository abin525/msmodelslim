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

from collections import deque
from typing import Any, Dict, List, Optional, Literal
import os
import time

import torch
from pydantic import Field, ConfigDict, model_validator
from torch import distributed as dist
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.impl.ssz import WeightPerChannelSsz, get_ext_offset, get_ext_scale
from msmodelslim.core.quantizer.linear import LinearQuantizer, LinearQConfig
from msmodelslim.ir.qal import QDType
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.config import ENV_VAR_SSZ_SHARED_OWNER_STRATEGY, ENV_VAR_SSZ_SHARED_SERIAL
from msmodelslim.utils.distributed import DistHelper
from msmodelslim.utils.logging import get_logger, logger_setter

# 由 ``DPLayerWiseRunner`` 在 ``mp.spawn`` 之前创建的 ``multiprocessing.Queue``，经 ``set_ssz_work_queue`` 注入子进程
_SSZ_WORK_QUEUE: Optional[Any] = None


def set_ssz_work_queue(q: Optional[Any]) -> None:
    """子进程内注册共享任务队列（仅分布式 spawn 路径）。"""
    global _SSZ_WORK_QUEUE
    _SSZ_WORK_QUEUE = q


def get_ssz_work_queue() -> Optional[Any]:
    return _SSZ_WORK_QUEUE


def clear_ssz_work_queue() -> None:
    global _SSZ_WORK_QUEUE
    _SSZ_WORK_QUEUE = None


def _ssz_shared_serial_reference_mode() -> bool:
    """环境变量 ``MSMODELSLIM_SSZ_SHARED_SERIAL`` 为真时走参考路径：各 rank 本地 SSZ forward，无 broadcast。"""
    v = os.environ.get(ENV_VAR_SSZ_SHARED_SERIAL, "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _ssz_shared_owner_strategy() -> str:
    """
    共享 SSZ phase1 的 owner 分配策略（仅影响 WeightPerChannelSsz；非 SSZ 仍各 rank 独立 forward）。

    - ``round_robin``（默认）：按 ``candidates`` **全局**下标 ``idx % world_size`` 指定 owner（与历史行为一致）。
      若列表中夹杂非 SSZ 模块，会打乱「仅 SSZ」之间的轮询均衡。
    - ``shared_queue``：只对 **SSZ 子列表** 建共享 FIFO 队列，按轮每 rank 取一个任务（deque 批量轮次），
      不依赖权重大小。异步「哪张卡空闲谁先拉下一个」在 ``torch.distributed`` 同步模型下需 rank0 异步
      recv 等机制；此处为确定性、全 rank 一致的队列轮次，避免 numel 启发式。
    """
    v = os.environ.get(ENV_VAR_SSZ_SHARED_OWNER_STRATEGY, "round_robin").strip().lower()
    if v in ("shared_queue", "queue", "deque", "fifo"):
        return "shared_queue"
    return "round_robin"


def _build_ssz_owner_map(
    model: nn.Module,
    candidates: List[str],
    world_size: int,
    strategy: str,
) -> Dict[str, int]:
    """返回 ``module_name -> owner_rank``，仅含 ``WeightPerChannelSsz`` 模块。"""
    ssz_names: List[str] = []
    for name in candidates:
        wq = model.get_submodule(name).weight_quantizer
        if isinstance(wq, WeightPerChannelSsz):
            ssz_names.append(name)

    if strategy == "round_robin":
        owner: Dict[str, int] = {}
        for idx, name in enumerate(candidates):
            wq = model.get_submodule(name).weight_quantizer
            if isinstance(wq, WeightPerChannelSsz):
                owner[name] = idx % world_size
        return owner

    # shared_queue: SSZ-only FIFO，按轮把队列头部分配给 rank 0..slot
    q = deque(range(len(ssz_names)))
    owner = {}
    while q:
        for slot in range(world_size):
            if not q:
                break
            si = q.popleft()
            owner[ssz_names[si]] = slot
    return owner


class LinearProcessorConfig(AutoProcessorConfig):
    type: Literal["linear_quant"] = "linear_quant"
    qconfig: LinearQConfig = Field(description="量化配置")
    include: List[str] = Field(default_factory=lambda: ["*"], description="包含的模块名称")
    exclude: List[str] = Field(default_factory=lambda: [], description="排除的模块名称")

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode='after')
    def validate_qconfig(self) -> 'LinearProcessorConfig':
        """校验qconfig字段中的量化配置"""
        LinearQuantizer(self.qconfig).validate_config()
        return self


# torch.dtype <-> int，仅用于 HCCL 下纯 tensor broadcast 的元数据头（避免 broadcast_object_list 与 HCCL 混用）
_TORCH_DTYPE_TO_ID = {
    torch.float32: 1,
    torch.float16: 2,
    torch.bfloat16: 3,
    torch.int8: 4,
    torch.int32: 5,
    torch.int64: 6,
}
_TORCH_ID_TO_DTYPE = {v: k for k, v in _TORCH_DTYPE_TO_ID.items()}

# QStorage 语义 dtype（QDType）与 int
_QDTYPE_TO_ID = {
    QDType.INT8: 1,
    QDType.INT4: 2,
}
_QID_TO_QDTYPE = {v: k for k, v in _QDTYPE_TO_ID.items()}

_HDR_MAGIC = 0x53535A5A  # 'SSZZ'
_HDR_LEN = 64
_MAX_SHAPE_DIMS = 8
# 布局: [0]=magic [1]=n_scale [2:10]=scale_shape [10]=n_off [11:19]=off_shape [19]=n_stor [20:28]=stor_shape
# [28]=qstorage_qdtype_id [29:32]=torch dtype id for scale/offset/stor


def _sync_device_for_profile(device: torch.device) -> None:
    """DEBUG 计时时在 NPU 侧同步，使耗时更接近真实墙钟（仅用于日志）。"""
    if device.type == "npu" and hasattr(torch, "npu"):
        torch.npu.synchronize()


def _broadcast_ssz_quantizer_state(
    wq: WeightPerChannelSsz, owner_rank: int, module_name: str = ""
) -> tuple[float, float]:
    """
    Owner rank 已完成 SSZ forward；仅用 dist.broadcast（张量）同步状态，兼容 HCCL/NPU。
    不使用 broadcast_object_list，避免与 HCCL 进程组/Store 交互异常。

    Returns:
        (comm_broadcast_ms, load_ms): 四次 ``broadcast`` 合计毫秒数；非 owner 上 ``load_quantized_from_broadcast_tensors`` 毫秒数（owner 为 0）。
    """
    _log = get_logger()
    rank = dist.get_rank()
    if rank == owner_rank:
        assert wq.is_quantized
        scale = get_ext_scale(wq.w_q_param)
        offset = get_ext_offset(wq.w_q_param)
        stor = wq.w_q_storage.value
        dev = stor.device
        qstor = wq.w_q_storage.dtype
        qid = _QDTYPE_TO_ID.get(qstor, _QDTYPE_TO_ID[QDType.INT8])
    else:
        dev = wq.weight.value.device
        qid = 0

    hdr = torch.zeros(_HDR_LEN, dtype=torch.long, device=dev)
    if rank == owner_rank:
        hdr[0] = _HDR_MAGIC
        ns, no, nw = len(scale.shape), len(offset.shape), len(stor.shape)
        hdr[1] = ns
        for i, d in enumerate(scale.shape[:_MAX_SHAPE_DIMS]):
            hdr[2 + i] = d
        hdr[10] = no
        for i, d in enumerate(offset.shape[:_MAX_SHAPE_DIMS]):
            hdr[11 + i] = d
        hdr[19] = nw
        for i, d in enumerate(stor.shape[:_MAX_SHAPE_DIMS]):
            hdr[20 + i] = d
        hdr[28] = qid
        hdr[29] = _TORCH_DTYPE_TO_ID.get(scale.dtype, 1)
        hdr[30] = _TORCH_DTYPE_TO_ID.get(offset.dtype, 1)
        hdr[31] = _TORCH_DTYPE_TO_ID.get(stor.dtype, 4)

    _sync_device_for_profile(dev)
    _t0 = time.perf_counter()
    dist.broadcast(hdr, src=owner_rank)
    _sync_device_for_profile(dev)
    _ms_hdr = (time.perf_counter() - _t0) * 1000.0

    if int(hdr[0].item()) != _HDR_MAGIC:
        raise RuntimeError("SSZ broadcast header magic mismatch after broadcast")

    def _read_shape(start: int) -> tuple:
        n = int(hdr[start].item())
        return tuple(int(hdr[start + 1 + i].item()) for i in range(n))

    shape_s = _read_shape(1)
    shape_o = _read_shape(10)
    shape_w = _read_shape(19)
    qid = int(hdr[28].item())
    dts = _TORCH_ID_TO_DTYPE[int(hdr[29].item())]
    dto = _TORCH_ID_TO_DTYPE[int(hdr[30].item())]
    dtw = _TORCH_ID_TO_DTYPE[int(hdr[31].item())]

    if rank == owner_rank:
        scale = get_ext_scale(wq.w_q_param)
        offset = get_ext_offset(wq.w_q_param)
        stor = wq.w_q_storage.value
    else:
        scale = torch.empty(shape_s, dtype=dts, device=dev)
        offset = torch.empty(shape_o, dtype=dto, device=dev)
        stor = torch.empty(shape_w, dtype=dtw, device=dev)

    # HCCL 要求 broadcast 张量 contiguous（scale/offset 可能为 view）
    scale = scale.contiguous()
    offset = offset.contiguous()
    stor = stor.contiguous()

    _ns = scale.numel()
    _no = offset.numel()
    _nw = stor.numel()

    _sync_device_for_profile(dev)
    _t0 = time.perf_counter()
    dist.broadcast(scale, src=owner_rank)
    _sync_device_for_profile(dev)
    _ms_s = (time.perf_counter() - _t0) * 1000.0

    _sync_device_for_profile(dev)
    _t0 = time.perf_counter()
    dist.broadcast(offset, src=owner_rank)
    _sync_device_for_profile(dev)
    _ms_o = (time.perf_counter() - _t0) * 1000.0

    _sync_device_for_profile(dev)
    _t0 = time.perf_counter()
    dist.broadcast(stor, src=owner_rank)
    _sync_device_for_profile(dev)
    _ms_w = (time.perf_counter() - _t0) * 1000.0

    _ms_load = 0.0
    if rank != owner_rank:
        _sync_device_for_profile(dev)
        _t0 = time.perf_counter()
        wq.load_quantized_from_broadcast_tensors(
            scale, offset, stor, _QID_TO_QDTYPE.get(qid, QDType.INT8)
        )
        _sync_device_for_profile(dev)
        _ms_load = (time.perf_counter() - _t0) * 1000.0

    _comm_total = _ms_hdr + _ms_s + _ms_o + _ms_w
    _log.debug(
        "LinearQuantProcessor SSZ broadcast: module=%s rank=%s owner=%s "
        "hdr_ms=%.3f scale_ms=%.3f(numel=%s) offset_ms=%.3f(numel=%s) stor_ms=%.3f(numel=%s) "
        "comm_sum_ms=%.3f load_ms=%.3f(non-owner only)",
        module_name or "<unknown>",
        rank,
        owner_rank,
        _ms_hdr,
        _ms_s,
        _ns,
        _ms_o,
        _no,
        _ms_w,
        _nw,
        _comm_total,
        _ms_load,
    )
    return _comm_total, _ms_load


def _warning_unmatched_pattern(name: str, config_set: ConfigSet) -> None:
    unmatched_keys = config_set.unmatched_keys()
    unmatched_keys = list(filter(lambda x: x != "*", unmatched_keys))
    if unmatched_keys:
        get_logger().warning(
            f"These {name} patterns are not matched any module, please ensure this is as expected: {unmatched_keys}")


@QABCRegistry.register(dispatch_key=LinearProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.linear_quant")
class LinearQuantProcessor(AutoSessionProcessor):
    def __init__(
            self,
            model: nn.Module,
            config: LinearProcessorConfig,
            adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self.include = ConfigSet(config.include)
        self.exclude = ConfigSet(config.exclude)

        self.dist_helper = None

    def is_data_free(self) -> bool:
        """
        判断是否是data free场景
        通过检查 LinearQuantizer 是否data free场景
        
        Returns:
            bool: 是否data free场景
        """
        return LinearQuantizer(self.config.qconfig).is_data_free()

    def support_distributed(self) -> bool:
        """
        判断是否支持分布式
        通过检查 LinearQuantizer 是否支持分布式来判断
        
        Returns:
            bool: 是否支持分布式
        """
        # 创建一个临时的 LinearQuantizer 实例来检查是否支持分布式
        temp_quantizer = LinearQuantizer(self.config.qconfig)
        return temp_quantizer.support_distributed()

    def post_run(self) -> None:
        _warning_unmatched_pattern("include", self.include)
        _warning_unmatched_pattern("exclude", self.exclude)

    def preprocess(self, request: BatchProcessRequest) -> None:
        # 在preprocess时创建DistHelper，传入prefix信息
        if dist.is_initialized():
            self.dist_helper = DistHelper(request.module, prefix=request.name)
        self._install_quantizer(request.name, request.module)
        self._materialize_shared_data_free_weights(request.name, request.module)

    def postprocess(self, request: BatchProcessRequest) -> None:
        self._deploy(request.name, request.module)
        # 清理分布式辅助类
        self.dist_helper = None

    def _install_quantizer(self, prefix: str, module: nn.Module) -> None:
        for name, submodule in module.named_modules(prefix=prefix):

            if not isinstance(submodule, nn.Linear):
                continue

            if name not in self.include:
                continue

            if name in self.exclude:
                continue

            self._process_linear(name, submodule)

    def _materialize_shared_data_free_weights(self, prefix: str, module: nn.Module) -> None:
        """
        对「共享模块 + data-free 权重量化器」：按 rank 分片只在一部分 rank 上执行首次 SSZ 计算（WeightPerChannelSsz），
        再广播量化状态到所有 rank；其它 data-free 权重量化器在各 rank 独立执行 forward 以触发计算（确定性）。

        并行路径（默认）：分两段执行：① 各 rank 先完成 phase1（非 SSZ 各 rank 独立 forward；SSZ 由 ``DPLayerWiseRunner`` 在 spawn 前创建的
        ``multiprocessing.Queue`` 中抢任务 id 执行，或由 ``MSMODELSLIM_SSZ_SHARED_OWNER_STRATEGY`` 静态分配 owner）；② ``dist.barrier()`` 后，
        再按模块顺序对所有 SSZ 依次 ``broadcast``。无进程间 Queue 时：``round_robin`` 或 ``shared_queue``（见 ``_build_ssz_owner_map``）。

        参考路径：设置 ``MSMODELSLIM_SSZ_SHARED_SERIAL=1`` 时，各 rank 对共享 SSZ 模块**各自**做完整 ``forward``，
        **不**做跨 rank 广播，语义对齐并行优化前；用于与默认并行路径的量化产物做 ``mstool cmp`` 对照。

        汇总行 ``SSZ profile summary``（计算 vs 通信 vs barrier）见 **DEBUG**；
        需 ``export MSMODELSLIM_LOG_LEVEL=debug``（见 ``msmodelslim.utils.config``）。
        """
        if not dist.is_initialized() or self.dist_helper is None:
            return

        candidates: List[str] = []
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, LinearQuantizer):
                continue
            if name not in self.include:
                continue
            if name in self.exclude:
                continue
            wq = submodule.weight_quantizer
            if not wq.is_data_free():
                continue
            if not self.dist_helper.is_shared(name):
                continue
            candidates.append(name)

        candidates.sort()
        if not candidates:
            return

        world_size = dist.get_world_size()
        rank = dist.get_rank()
        _log = get_logger()
        _t_total = time.perf_counter()
        _log.debug(
            "LinearQuantProcessor: shared data-free weight materialize start, "
            "modules=%s rank=%s/%s names=%s",
            len(candidates),
            rank,
            world_size,
            candidates[:16] if len(candidates) <= 16 else candidates[:16] + ["..."],
        )

        if world_size == 1:
            for name in candidates:
                wq = self.model.get_submodule(name).weight_quantizer
                with torch.no_grad():
                    _ = wq.forward(None)
            _log.debug(
                "LinearQuantProcessor: shared data-free materialize done (world_size=1), total_ms=%.3f",
                (time.perf_counter() - _t_total) * 1000.0,
            )
            return

        if _ssz_shared_serial_reference_mode():
            _log.info(
                "%s: shared data-free SSZ 使用参考路径（各 rank 本地 forward，无 broadcast），rank=%s/%s",
                ENV_VAR_SSZ_SHARED_SERIAL,
                rank,
                world_size,
            )
            _t_serial = time.perf_counter()
            _compute_serial_ms = 0.0
            for name in candidates:
                lq = self.model.get_submodule(name)
                wq = lq.weight_quantizer
                if isinstance(wq, WeightPerChannelSsz):
                    _dev = wq.weight.value.device
                    _sync_device_for_profile(_dev)
                    _t0 = time.perf_counter()
                    with torch.no_grad():
                        _ = wq.forward(None)
                    _sync_device_for_profile(_dev)
                    _m = (time.perf_counter() - _t0) * 1000.0
                    _compute_serial_ms += _m
                    _log.debug(
                        "LinearQuantProcessor SSZ serial-ref forward: module=%s rank=%s ms=%.3f",
                        name,
                        rank,
                        _m,
                    )
                else:
                    _dev = wq.weight.value.device
                    _sync_device_for_profile(_dev)
                    _t0 = time.perf_counter()
                    with torch.no_grad():
                        _ = wq.forward(None)
                    _sync_device_for_profile(_dev)
                    _m = (time.perf_counter() - _t0) * 1000.0
                    _compute_serial_ms += _m
                    _log.debug(
                        "LinearQuantProcessor non-SSZ data-free forward (serial-ref): module=%s rank=%s ms=%.3f",
                        name,
                        rank,
                        _m,
                    )
            _t_barrier0 = time.perf_counter()
            dist.barrier()
            _barrier_serial_ms = (time.perf_counter() - _t_barrier0) * 1000.0
            _log.debug(
                "LinearQuantProcessor SSZ profile summary (serial-ref, no HCCL broadcast) rank=%s/%s: "
                "compute_forward_ms=%.3f barrier_ms=%.3f phase_wall_ms=%.3f",
                rank,
                world_size,
                _compute_serial_ms,
                _barrier_serial_ms,
                (time.perf_counter() - _t_serial) * 1000.0,
            )
            _log.debug(
                "LinearQuantProcessor: serial-ref materialize done rank=%s wall_ms=%.3f",
                rank,
                (time.perf_counter() - _t_serial) * 1000.0,
            )
            _log.debug(
                "LinearQuantProcessor: shared data-free materialize done, total_ms=%.3f modules=%s",
                (time.perf_counter() - _t_total) * 1000.0,
                len(candidates),
            )
            return

        _wq = get_ssz_work_queue()
        if _wq is not None and world_size > 1:
            _log.info(
                "LinearQuantProcessor SSZ phase1: multiprocessing work_queue (rank0 enqueue task ids, ranks steal)"
            )
            ssz_names: List[str] = []
            for name in candidates:
                wq = self.model.get_submodule(name).weight_quantizer
                if isinstance(wq, WeightPerChannelSsz):
                    ssz_names.append(name)

            _t_phase1 = time.perf_counter()
            _compute_phase1_ms = 0.0
            # 非 SSZ：各 rank 同步按序 forward（与原先 interleaved 顺序相比，先跑完所有非 SSZ 再抢 SSZ）
            for name in candidates:
                lq = self.model.get_submodule(name)
                wq = lq.weight_quantizer
                if isinstance(wq, WeightPerChannelSsz):
                    continue
                _dev = wq.weight.value.device
                _sync_device_for_profile(_dev)
                _t0 = time.perf_counter()
                with torch.no_grad():
                    _ = wq.forward(None)
                _sync_device_for_profile(_dev)
                _m = (time.perf_counter() - _t0) * 1000.0
                _compute_phase1_ms += _m
                _log.debug(
                    "LinearQuantProcessor non-SSZ data-free forward (phase1): module=%s rank=%s ms=%.3f",
                    name,
                    rank,
                    _m,
                )

            dist.barrier()
            if rank == 0:
                for i in range(len(ssz_names)):
                    _wq.put(i)
                for _ in range(world_size):
                    _wq.put(None)

            local_owner: Dict[str, int] = {}
            while True:
                item = _wq.get()
                if item is None:
                    break
                name = ssz_names[item]
                lq = self.model.get_submodule(name)
                wq = lq.weight_quantizer
                _dev = wq.weight.value.device
                _sync_device_for_profile(_dev)
                _t0 = time.perf_counter()
                with torch.no_grad():
                    _ = wq.forward(None)
                _sync_device_for_profile(_dev)
                _m = (time.perf_counter() - _t0) * 1000.0
                _compute_phase1_ms += _m
                local_owner[name] = rank
                _log.debug(
                    "LinearQuantProcessor SSZ owner forward (phase1, queue steal): module=%s rank=%s owner_ms=%.3f",
                    name,
                    rank,
                    _m,
                )

            gathered: List[Optional[Dict[str, int]]] = [None] * world_size
            dist.all_gather_object(gathered, local_owner)
            _owner_map = {}
            for d in gathered:
                if d:
                    _owner_map.update(d)

            _phase1_wall_ms = (time.perf_counter() - _t_phase1) * 1000.0
            _log.debug(
                "LinearQuantProcessor: phase1 (queue SSZ + non-SSZ) done rank=%s wall_ms=%.3f sum_forward_ms=%.3f",
                rank,
                _phase1_wall_ms,
                _compute_phase1_ms,
            )
            _t_barrier = time.perf_counter()
            dist.barrier()
            _barrier_ms = (time.perf_counter() - _t_barrier) * 1000.0
            _log.debug(
                "LinearQuantProcessor: barrier after phase1 (queue path), rank=%s barrier_ms=%.3f",
                rank,
                _barrier_ms,
            )
        else:
            _strategy = _ssz_shared_owner_strategy()
            _owner_map = _build_ssz_owner_map(self.model, candidates, world_size, _strategy)
            if _strategy == "shared_queue" and _owner_map:
                _per = [0] * world_size
                for _n, _r in _owner_map.items():
                    _per[_r] += 1
                _log.info(
                    "LinearQuantProcessor SSZ owner strategy=%s per_rank_ssz_count=%s",
                    _strategy,
                    _per,
                )

            # 并行路径 — 阶段 1：各 rank 只跑自己负责的 SSZ forward；非 SSZ 的共享 data-free 在各 rank 独立 forward
            _t_phase1 = time.perf_counter()
            _compute_phase1_ms = 0.0
            for name in candidates:
                lq = self.model.get_submodule(name)
                wq = lq.weight_quantizer
                if isinstance(wq, WeightPerChannelSsz):
                    owner_rank = _owner_map[name]
                    if rank == owner_rank:
                        _dev = wq.weight.value.device
                        _sync_device_for_profile(_dev)
                        _t0 = time.perf_counter()
                        with torch.no_grad():
                            _ = wq.forward(None)
                        _sync_device_for_profile(_dev)
                        _m = (time.perf_counter() - _t0) * 1000.0
                        _compute_phase1_ms += _m
                        _log.debug(
                            "LinearQuantProcessor SSZ owner forward (phase1): module=%s rank=%s owner_ms=%.3f",
                            name,
                            rank,
                            _m,
                        )
                else:
                    _dev = wq.weight.value.device
                    _sync_device_for_profile(_dev)
                    _t0 = time.perf_counter()
                    with torch.no_grad():
                        _ = wq.forward(None)
                    _sync_device_for_profile(_dev)
                    _m = (time.perf_counter() - _t0) * 1000.0
                    _compute_phase1_ms += _m
                    _log.debug(
                        "LinearQuantProcessor non-SSZ data-free forward (phase1): module=%s rank=%s ms=%.3f",
                        name,
                        rank,
                        _m,
                    )

            _phase1_wall_ms = (time.perf_counter() - _t_phase1) * 1000.0
            _log.debug(
                "LinearQuantProcessor: phase1 (all local forwards) done rank=%s wall_ms=%.3f sum_forward_ms=%.3f",
                rank,
                _phase1_wall_ms,
                _compute_phase1_ms,
            )
            _t_barrier = time.perf_counter()
            dist.barrier()
            _barrier_ms = (time.perf_counter() - _t_barrier) * 1000.0
            _log.debug(
                "LinearQuantProcessor: barrier after phase1, rank=%s barrier_ms=%.3f",
                rank,
                _barrier_ms,
            )

        # 阶段 2：按固定顺序对所有 SSZ 做广播（各 rank 在同一序列上调用 broadcast，顺序一致）
        _t_phase2 = time.perf_counter()
        _comm_broadcast_sum_ms = 0.0
        _load_nonowner_sum_ms = 0.0
        for name in candidates:
            lq = self.model.get_submodule(name)
            wq = lq.weight_quantizer
            if not isinstance(wq, WeightPerChannelSsz):
                continue
            owner_rank = _owner_map[name]
            _t_bc = time.perf_counter()
            _c_ms, _l_ms = _broadcast_ssz_quantizer_state(wq, owner_rank, module_name=name)
            _comm_broadcast_sum_ms += _c_ms
            _load_nonowner_sum_ms += _l_ms
            _log.debug(
                "LinearQuantProcessor SSZ broadcast (phase2): module=%s rank=%s owner=%s wall_ms=%.3f comm_ms=%.3f load_ms=%.3f",
                name,
                rank,
                owner_rank,
                (time.perf_counter() - _t_bc) * 1000.0,
                _c_ms,
                _l_ms,
            )

        _phase2_wall_ms = (time.perf_counter() - _t_phase2) * 1000.0
        _log.debug(
            "LinearQuantProcessor: phase2 (all SSZ sync) wall_ms=%.3f rank=%s sum_comm_broadcast_ms=%.3f sum_load_nonowner_ms=%.3f",
            _phase2_wall_ms,
            rank,
            _comm_broadcast_sum_ms,
            _load_nonowner_sum_ms,
        )
        _log.info(
            "LinearQuantProcessor SSZ timing: phase1_wall_ms=%.3f phase2_wall_ms=%.3f barrier_after_phase1_ms=%.3f rank=%s/%s",
            _phase1_wall_ms,
            _phase2_wall_ms,
            _barrier_ms,
            rank,
            world_size,
        )
        _compute_total_ms = _compute_phase1_ms + _load_nonowner_sum_ms
        _log.debug(
            "LinearQuantProcessor SSZ profile summary (parallel) rank=%s/%s: "
            "compute_ms=%.3f (phase1_forward=%.3f phase2_load_nonowner=%.3f) "
            "comm_hccl_broadcast_ms=%.3f barrier_ms=%.3f total_wall_ms=%.3f",
            rank,
            world_size,
            _compute_total_ms,
            _compute_phase1_ms,
            _load_nonowner_sum_ms,
            _comm_broadcast_sum_ms,
            _barrier_ms,
            (time.perf_counter() - _t_total) * 1000.0,
        )
        _log.debug(
            "LinearQuantProcessor: shared data-free materialize done, total_ms=%.3f modules=%s",
            (time.perf_counter() - _t_total) * 1000.0,
            len(candidates),
        )

    def _deploy(self, prefix: str, module: nn.Module) -> None:
        for name, submodule in module.named_modules(prefix=prefix):
            if hasattr(submodule, "deploy"):
                self.model.set_submodule(name, submodule.deploy())

    def _process_linear(self, full_name: str, module: nn.Linear) -> None:
        """
        处理线性层，判断是否需要启用同步操作
        
        同步操作的启用条件：
        1. 分布式已启动 (dist.is_initialized())
        2. 该模块是共享的 (is_shared)
        
        Args:
            full_name: 模块全名
            module: 线性层模块
        """
        quantizer = LinearQuantizer(self.config.qconfig)

        # 判断是否需要启用同步操作
        if self.dist_helper is not None and self.dist_helper.is_shared(full_name):
            quantizer.enable_sync()

        quantizer.setup(module)
        self.model.set_submodule(full_name, quantizer)
