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


from typing import Optional, Literal, List

import torch
import torch.distributed as dist
from pydantic import Field, ConfigDict
from torch import nn

from msmodelslim.ir.api import calculate_qparam
from msmodelslim.ir.qal import QScope, QDType, QABCRegistry
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.ir import FakeQuantActivationPerHead, FakeQuantActivationPerToken
from msmodelslim.core.observer.recall_window import RecallWindowObserver, RecallWindowObserverConfig
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.distributed.dist_helper import DistHelper, is_rank_zero
from .interface import FA3QuantAdapterInterface, FA3QuantPlaceHolder


class FA3QuantProcessorConfig(AutoProcessorConfig):
    type: Literal["fa3_quant"] = "fa3_quant"
    qconfig: Optional[QConfig] = Field(default=None, description="量化配置，默认使用INT8 per-head symmetric")
    include: List[str] = Field(default_factory=lambda: ["*"], description="包含的模块名称")
    exclude: List[str] = Field(default_factory=lambda: [], description="排除的模块名称")

    model_config = ConfigDict(extra="forbid")

    def __init__(self, **data):
        super().__init__(**data)
        # 如果没有提供qconfig，使用默认的INT8 per-head symmetric配置
        if self.qconfig is None:
            self.qconfig = QConfig(
                dtype=QDType.INT8,
                scope=QScope.PER_HEAD,
                symmetric=True,
                method="minmax"
            )


class _FA3PerHeadObserver(nn.Module):
    """监测器：复用 MsMinMaxObserver 的按维度统计，得到 per-head min/max。"""

    def __init__(self, ratio: float = 1.0, dist_helper: Optional[DistHelper] = None, name: str = ""):
        super().__init__()
        self._observer = RecallWindowObserver(
            RecallWindowObserverConfig(
                ratio=ratio,
                dim=-1,
                keepdim=True))
        self._dist_helper = dist_helper
        self._name = name

    @property
    def min_val(self) -> Optional[torch.Tensor]:
        return self._observer.get_min()

    @property
    def max_val(self) -> Optional[torch.Tensor]:
        return self._observer.get_max()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 对 (B, H, S, D) 按 [0, 2, 3] 归约，保留 H 维；keepdim=True 得到形如 (1, H, 1, 1)
        samples = x.contiguous().view(x.shape[1], -1)
        # 只有 shared 模块才需要在 forward 时同步
        sync = self._dist_helper is not None and self._dist_helper.is_shared(self._name)
        self._observer.update(samples, sync=sync)
        return x

    def sync_stats_across_ranks(self) -> None:
        """
        对 shared 模块的统计量执行跨卡 all_reduce 同步。

        min 取所有卡的最小值，max 取所有卡的最大值，
        以确保量化范围覆盖所有卡的数据。
        """
        if self._dist_helper is None or not self._dist_helper.is_shared(self._name):
            return

        if not dist.is_initialized():
            return

        min_v = self._observer.get_min()
        max_v = self._observer.get_max()

        if min_v is None or max_v is None:
            return

        # all_reduce 是求和操作，min 需要取负后求和再取负
        # max 直接求和（取平均）即可
        world_size = dist.get_world_size()
        if world_size <= 1:
            return

        # 对 min 取 all_reduce min
        dist.all_reduce(min_v, op=dist.ReduceOp.MIN)
        # 对 max 取 all_reduce max
        dist.all_reduce(max_v, op=dist.ReduceOp.MAX)

        # 将同步后的值写回 observer
        self._observer.set_min_max(min_v, max_v)


def _sync_qparam_across_ranks(min_v: torch.Tensor, max_v: torch.Tensor) -> tuple:
    """
    跨卡同步量化统计量并计算 qparam。

    对所有 rank 的 min 取 MIN op，对 max 取 MAX op，
    然后用同步后的统计量计算 qparam。

    由于 calculate_qparam 是纯函数，所有 rank 用相同输入会得到相同输出，
    因此无需广播 qparam 结果。

    Args:
        min_v: 本卡采集的 min 值，形状 (H,)
        max_v: 本卡采集的 max 值，形状 (H,)

    Returns:
        tuple: (同步后的 min, 同步后的 max)
    """
    if not dist.is_initialized():
        return min_v, max_v

    world_size = dist.get_world_size()
    if world_size == 1:
        return min_v, max_v

    # 克隆以避免修改原始数据
    min_sync = min_v.clone()
    max_sync = max_v.clone()

    # 对 min 取所有卡的最小值，对 max 取所有卡的最大值
    dist.all_reduce(min_sync, op=dist.ReduceOp.MIN)
    dist.all_reduce(max_sync, op=dist.ReduceOp.MAX)

    return min_sync, max_sync


@QABCRegistry.register(dispatch_key=FA3QuantProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.fa3_quant")
class FA3QuantProcessor(AutoSessionProcessor):
    def __init__(
            self,
            model: nn.Module,
            config: FA3QuantProcessorConfig,
            adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        if not isinstance(adapter, FA3QuantAdapterInterface):
            raise UnsupportedError(
                f"Adapter {adapter.__class__.__name__} does not implement FA3QuantAdapterInterface",
                action="Please implement FA3QuantAdapterInterface"
            )
        self.adapter = adapter
        self.include = ConfigSet(config.include)
        self.exclude = ConfigSet(config.exclude)
        self.dist_helper: Optional[DistHelper] = None

    def is_data_free(self) -> bool:
        return self.config.qconfig.scope == QScope.PER_TOKEN

    def support_distributed(self) -> bool:
        return True

    def preprocess(self, request: BatchProcessRequest) -> None:
        if dist.is_initialized():
            self.dist_helper = DistHelper(request.module, prefix=request.name)
            get_logger().info(f"FA3QuantProcessor initialized with DistHelper for {request.name}")

        # 1) 调用适配器接口注入占位模块（如果提供）
        try:
            self.adapter.inject_fa3_placeholders(
                request.name,
                request.module,
                lambda module_name: (module_name in self.include and module_name not in self.exclude)
            )
        except Exception as e:
            get_logger().warning(f"install fa3 placeholders at {request.name} failed: {e}")

        # 2) 将占位模块替换为监测器
        for name, submodule in request.module.named_modules(prefix=request.name):
            if isinstance(submodule, FA3QuantPlaceHolder):
                observer = _FA3PerHeadObserver(
                    ratio=submodule.get_ratio(),
                    dist_helper=self.dist_helper,
                    name=name
                )
                self.model.set_submodule(name, observer)

    def postprocess(self, request: BatchProcessRequest) -> None:
        qconfig = self.config.qconfig

        if dist.is_initialized():
            world_size = dist.get_world_size()
            if is_rank_zero():
                get_logger().info(
                    f"FA3 multi-card postprocess: {world_size} cards, "
                    f"scope={qconfig.scope}"
                )

        # 遍历所有 observer，先同步统计量，再创建 IR
        for name, submodule in request.module.named_modules(prefix=request.name):
            if not isinstance(submodule, _FA3PerHeadObserver):
                continue

            # 关键修改1：对 shared 模块执行跨卡 all_reduce 同步
            if dist.is_initialized() and self.dist_helper is not None:
                if self.dist_helper.is_shared(name):
                    submodule.sync_stats_across_ranks()

            if qconfig.scope == QScope.PER_HEAD:
                # per-head 需要从 observer 获取统计数据
                if submodule.min_val is None:
                    raise UnsupportedError(
                        f"FA3 quantization at {name} collected no calibration data",
                        action="Please ensure a calibration run covers this attention path before postprocess"
                    )
                # 形状 (1, H, 1, 1) → (H,)
                min_v = submodule.min_val.squeeze()
                max_v = submodule.max_val.squeeze()

                # 关键修改2：使用 all_reduce 同步后的统计量计算 qparam
                # 由于 calculate_qparam 是纯函数，所有 rank 用相同输入得到相同输出
                min_v_sync, max_v_sync = _sync_qparam_across_ranks(min_v, max_v)

                q_param = calculate_qparam(
                    min_val=min_v_sync,
                    max_val=max_v_sync,
                    q_dtype=qconfig.dtype,
                    q_scope=qconfig.scope,
                    symmetric=qconfig.symmetric,
                )
                ir = FakeQuantActivationPerHead(q_param)
                self.model.set_submodule(name, ir)

            # per-token 不需要 observer，直接创建 IR
            elif qconfig.scope == QScope.PER_TOKEN:
                from msmodelslim.ir.qal import QParam, QScheme
                q_param = QParam(scheme=self.config.qconfig.to_scheme())
                ir = FakeQuantActivationPerToken(q_param)
                self.model.set_submodule(name, ir)

        # 清理 dist_helper
        self.dist_helper = None
