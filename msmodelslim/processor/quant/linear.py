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

from typing import Any, Dict, List, Optional, Literal

import torch
from pydantic import Field, ConfigDict, model_validator
from torch import distributed as dist
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.base import AutoWeightQuantizer
from msmodelslim.core.quantizer.linear import LinearQuantizer, LinearQConfig
from msmodelslim.core.runner.distributed_task_scheduler import (
    DistributedTaskScheduler,
    ModuleSyncRegistry,
    TaskDescriptor,
)
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.logging import get_logger, logger_setter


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


def _shared_data_free_weight_forward_worker(task: TaskDescriptor, exec_context: Dict[str, Any]) -> None:
    model = exec_context["model"]
    module_name = task.payload["module_name"]
    wq = model.get_submodule(module_name).weight_quantizer
    with torch.no_grad():
        _ = wq.forward(None)
    return None


def _sync_auto_weight_quantizer_data_free_shared(task, record, sync_ctx, module: nn.Module) -> None:
    _ = task
    # 非 SSZ 的 data-free quantizer：在非 owner rank 本地物化，保持跨 rank 一致可用
    if sync_ctx.rank != record.executor_rank:
        with torch.no_grad():
            _ = module.forward(None)


def _warning_unmatched_pattern(name: str, config_set: ConfigSet) -> None:
    unmatched_keys = config_set.unmatched_keys()
    unmatched_keys = list(filter(lambda x: x != "*", unmatched_keys))
    if unmatched_keys:
        get_logger().warning(
            f"These {name} patterns are not matched any module, please ensure this is as expected: {unmatched_keys}")


ModuleSyncRegistry.register_type(AutoWeightQuantizer, _sync_auto_weight_quantizer_data_free_shared)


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
        self.adapter = adapter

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
        self._init_dist_helper(request)
        self._install_quantizer(request.name, request.module)
        self._init_dist_helper(request)
        self._materialize_shared_data_free_weights(request.name, request.module)

    def postprocess(self, request: BatchProcessRequest) -> None:
        self._deploy(request.name, request.module)
        self._uninit_dist_helper()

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
        提前触发共享层上的 data-free ``weight_quantizer`` 参数计算。

        该函数只负责收集候选层并提交任务；任务分流、执行归属和跨 rank 同步细节统一由
        ``DistributedTaskScheduler`` 处理，避免在 processor 侧重复实现调度逻辑。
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

        disable_parallel = self._disable_dts_parallel_sync()
        with DistributedTaskScheduler(
            model=self.model,
            worker_fn=_shared_data_free_weight_forward_worker,
            disable_parallel=disable_parallel,
        ) as scheduler:
            for name in candidates:
                scheduler.submit(
                    TaskDescriptor(
                        task_id=f"linear_data_free::{name}",
                        task_type="linear_data_free_shared",
                        payload={"module_name": name},
                        dependencies=[f"{name}.weight_quantizer"],
                        sync_fn=None,
                    )
                )
            scheduler.run()

    def _disable_dts_parallel_sync(self) -> bool:
        """
        由模型适配器声明是否关闭 DTS 并行/同步。

        仅在分布式场景下生效；若适配器未声明该能力，则保持默认行为。
        """
        if not dist.is_initialized():
            return False
        if self.adapter is None:
            return False
        disable_fn = getattr(self.adapter, "disable_dts_parallel_sync", None)
        if not callable(disable_fn):
            return False
        return bool(disable_fn())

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

        实际仅对「非 data-free」的激活/权重量化器调用 ``enable_sync``（如校准 MinMax），
        data-free（如 per-token 激活、SSZ 权重量化）不启用 observer 跨 rank 同步。
        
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
