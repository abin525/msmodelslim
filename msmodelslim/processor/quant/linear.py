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

from typing import List, Optional, Literal, Annotated

from pydantic import Field, model_validator, AfterValidator
import torch
from torch import distributed as dist
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.linear import LinearQuantizer, LinearQConfig
from msmodelslim.core.quantizer.impl.gptq import WeightPerChannelGPTQ, WeightPerGroupGPTQ
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.distributed import DistHelper, DistributedTaskScheduler
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.validation.pydantic import validate_str_length


def _is_gptq_weight_quantizer(weight_quantizer: nn.Module) -> bool:
    return isinstance(weight_quantizer, (WeightPerChannelGPTQ, WeightPerGroupGPTQ))


class LinearProcessorConfig(AutoProcessorConfig):
    type: Literal["linear_quant"] = "linear_quant"
    qconfig: LinearQConfig = Field(description="量化配置")
    include: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(
        default_factory=lambda: ["*"], description="包含的模块名称"
    )
    exclude: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(
        default_factory=lambda: [], description="排除的模块名称"
    )

    @model_validator(mode='after')
    def validate_qconfig(self) -> 'LinearProcessorConfig':
        """校验qconfig字段中的量化配置"""
        LinearQuantizer(self.qconfig).validate_config()
        return self


def _warning_unmatched_pattern(name: str, config_set: ConfigSet) -> None:
    unmatched_keys = config_set.unmatched_keys()
    unmatched_keys = list(filter(lambda x: x != "*", unmatched_keys))
    if unmatched_keys:
        get_logger().warning(
            "These %s patterns are not matched any module, please ensure this is as expected: %s", name, unmatched_keys
        )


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
        # 通过 DTS 调度共享 data-free 权重量化（内层按 weight_quantizer 逐模块过滤）
        if dist.is_initialized() and self.dist_helper is not None:
            self._calibrate_shared_data_free_with_dts(request.name, request.module)

    def postprocess(self, request: BatchProcessRequest) -> None:
        # 校准结束后合并 Gram / 构造 Hessian（单卡与多卡均走此路径）
        self._finalize_gptq_gram_stats(request.name, request.module)
        # 校准结束后统一合并 Histogram 激活量化直方图（多卡）
        self._finalize_histogram_sync(request.name, request.module)
        if dist.is_initialized() and self.dist_helper is not None:
            self._quantize_gptq_with_dts(request.name, request.module)
        self._deploy(request.name, request.module)
        # 清理分布式辅助类
        self.dist_helper = None

    def _finalize_histogram_sync(self, prefix: str, module: nn.Module) -> None:
        """校准 forward 结束后，对启用了 sync 的 Histogram 激活量化器统一跨 rank 合并直方图。

        forward 阶段各 rank 本地累积直方图（不做通信）；此处统一 all_gather 合并，
        避免 MoE 稀疏激活下部分 rank 的专家未被路由（forward 未调用）导致 collective
        参与不一致而死锁。local_only 模块的量化器 sync=False，finalize_sync 直接返回。
        """
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, LinearQuantizer):
                continue
            iq = submodule.input_quantizer
            if hasattr(iq, "finalize_sync"):
                iq.finalize_sync()

    def _install_quantizer(self, prefix: str, module: nn.Module) -> None:
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, nn.Linear):
                continue

            if name not in self.include:
                continue

            if name in self.exclude:
                continue

            self._process_linear(name, submodule)

    def _deploy(self, prefix: str, module: nn.Module) -> None:
        for name, submodule in module.named_modules(prefix=prefix):
            if not hasattr(submodule, "deploy"):
                continue
            if isinstance(submodule, LinearQuantizer) and self._should_keep_float_linear(submodule):
                get_logger().warning(
                    "Linear %s received no calibration activations; "
                    "keeping float Linear (skip GPTQ deploy). "
                    "This may happen for unused MoE experts.",
                    name,
                )
                self.model.set_submodule(name, self._restore_float_linear(submodule))
                continue
            self.model.set_submodule(name, submodule.deploy())

    @staticmethod
    def _should_keep_float_linear(submodule: LinearQuantizer) -> bool:
        """未收集到激活的 GPTQ Linear：无法安全 deploy，回退为 float。"""
        wq = submodule.weight_quantizer
        if not _is_gptq_weight_quantizer(wq):
            return False
        if not wq._hessian_finalized:
            wq.finalize_hessian_for_quant()
        return not wq.is_calibration_ready()

    @staticmethod
    def _restore_float_linear(submodule: LinearQuantizer) -> nn.Linear:
        """用量化器中保存的浮点权重还原 nn.Linear。"""
        weight = submodule.weight_quantizer.weight.value
        bias = submodule.bias
        linear = nn.Linear(
            weight.shape[1],
            weight.shape[0],
            bias=bias is not None,
            device=weight.device,
            dtype=weight.dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(weight)
            if bias is not None:
                linear.bias.copy_(bias)
        return linear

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

    def _calibrate_shared_data_free_with_dts(self, prefix: str, module: nn.Module) -> None:
        """通过 DTS 调度共享 data-free 权重量化器的 calibrate 计算。"""
        candidates: List[str] = []
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, LinearQuantizer):
                continue
            if name not in self.include or name in self.exclude:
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

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        get_logger().debug(
            "LinearQuantProcessor DTS: submitting %s shared data-free tasks, rank=%s/%s",
            len(candidates),
            rank,
            world_size,
        )

        with DistributedTaskScheduler(self.model) as dts:
            for name in candidates:
                dts.submit(
                    fn=self._dts_calibrate_forward,
                    args=(name,),
                    dependencies=[name + ".weight_quantizer"],
                    parallel=True,
                )
            dts.run()

    def _dts_calibrate_forward(self, module_name: str) -> None:
        """在 executor rank 上执行 weight_quantizer.forward() 完成 calibrate。"""
        lq = self.model.get_submodule(module_name)
        wq = lq.weight_quantizer
        with torch.no_grad():
            _ = wq.forward(None)

    def _finalize_gptq_gram_stats(self, prefix: str, module: nn.Module) -> None:
        """校准 forward 结束后，对 GPTQ 模块合并 Gram 统计量并构造 Hessian。"""
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, LinearQuantizer):
                continue
            if name not in self.include or name in self.exclude:
                continue
            wq = submodule.weight_quantizer
            if not _is_gptq_weight_quantizer(wq):
                continue
            if not self._should_process_gptq_module(name):
                continue
            ready = wq.finalize_hessian_for_quant()
            if not ready:
                get_logger().warning(
                    "Skipping GPTQ for %s: no calibration activations on any rank "
                    "(Linear may be an unused MoE expert).",
                    name,
                )

    def _quantize_gptq_with_dts(self, prefix: str, module: nn.Module) -> None:
        """通过 DTS 并行调度 GPTQ 权重量化（Hessian 已确定，各层相互独立）。"""
        candidates: List[str] = []
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, LinearQuantizer):
                continue
            if name not in self.include or name in self.exclude:
                continue
            wq = submodule.weight_quantizer
            if not _is_gptq_weight_quantizer(wq):
                continue
            if not self._should_process_gptq_module(name):
                continue
            if not wq.is_calibration_ready():
                continue
            candidates.append(name)

        candidates.sort()
        if not candidates:
            return

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        get_logger().debug(
            "LinearQuantProcessor DTS: submitting %s GPTQ quantize tasks, rank=%s/%s",
            len(candidates),
            rank,
            world_size,
        )

        with DistributedTaskScheduler(self.model) as dts:
            for name in candidates:
                dts.submit(
                    fn=self._dts_gptq_quantize,
                    args=(name,),
                    dependencies=[name + ".weight_quantizer"],
                    parallel=True,
                )
            dts.run()

    def _should_process_gptq_module(self, name: str) -> bool:
        """shared 模块所有 rank 参与；local_only 模块仅持有该模块的 rank 参与。"""
        if self.dist_helper is None:
            return True
        if self.dist_helper.is_shared(name):
            return True
        return self.dist_helper.is_local(name)

    def _dts_gptq_quantize(self, module_name: str) -> None:
        """在 executor rank 上执行 GPTQ 权重量化（get_q_storage）。"""
        lq = self.model.get_submodule(module_name)
        wq = lq.weight_quantizer
        with torch.no_grad():
            _ = wq.get_q_storage()
