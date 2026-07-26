#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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

"""激活值采集 Processor。

将每个目标层（默认 ``nn.Linear``）的前向输出激活写入当前上下文
``ctx[layer_name].state[state_key]``，用于验收"上下文容量自适应拓展"特性：
写入会触发多级缓存按容量水位自动下放（device -> memory -> disk）与读时提升，
容量耗尽时抛出 ``ContextCapacityError``。
"""

import functools
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import AfterValidator, Field
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.context import get_current_context
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.analysis.methods_base import AnalysisTargetMatcher
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.utils.exception import UnexpectedError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.validation.pydantic import validate_str_length

try:  # torch 为可选依赖（与项目其它 processor 一致）
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


class ActivationCollectorProcessorConfig(AutoProcessorConfig):
    """激活值采集 Processor 配置。"""

    type: Literal["activation_collector"] = "activation_collector"
    patterns: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(
        default_factory=lambda: ["*"],
        description="目标层名匹配模式（fnmatch），默认匹配所有层",
    )
    state_key: str = Field(
        default="act",
        description="激活值写入 ctx[layer_name].state 时的键名",
    )
    detach: bool = Field(
        default=True,
        description="是否将捕获的激活从计算图中 detach",
    )


class _LinearMatcher(AnalysisTargetMatcher):
    """匹配 nn.Linear 叶子层。"""

    def _matches(self, module: nn.Module) -> bool:
        return isinstance(module, nn.Linear)


@QABCRegistry.register(dispatch_key=ActivationCollectorProcessorConfig, abc_class=AutoSessionProcessor)
class ActivationCollectorProcessor(AutoSessionProcessor):
    """采集各目标层前向激活并写入当前上下文。

    生命周期：
      - ``pre_run``：校验上下文存在。
      - ``preprocess``：在目标 ``nn.Linear`` 上注册前向 hook。
      - ``process``（基类）：执行前向，hook 触发将激活暂存到 ``_activations``。
      - ``postprocess``：将暂存的激活写入 ``ctx[layer_name].state[state_key]``，
        触发多级缓存的选层/下放/提升；移除 hook。
      - ``post_run``：输出采集层计数。
    """

    def __init__(
        self,
        model: nn.Module,
        config: ActivationCollectorProcessorConfig,
        adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self._matcher = _LinearMatcher()
        self._target_layers: List[str] = []
        self._activations: Dict[str, Any] = {}
        self._hook_handles: Dict[str, Any] = {}
        self._collected_layers: List[str] = []
        self._logger = get_logger()

    @property
    def support_distributed(self) -> bool:
        """激活值采集支持分布式：每 rank 采集自己分到的层，写入本地上下文。"""
        return True

    def pre_run(self) -> None:
        ctx = get_current_context()
        if ctx is None:
            raise UnexpectedError("No context is working.")

    def preprocess(self, request: BatchProcessRequest) -> None:
        all_layers = self._matcher.get_target_layers(request.module, request.name)
        self._target_layers = self._matcher.filter_layers_by_patterns(all_layers, self.config.patterns)
        self._logger.debug(
            "ActivationCollector preprocess: %d target layers for %s",
            len(self._target_layers),
            request.name,
        )
        if not self._target_layers:
            self._logger.warning(
                "No target layers found matching patterns %s for %s. "
                "Please check the patterns and model structure.",
                self.config.patterns,
                request.name,
            )
        for sub_name, sub_module in request.module.named_modules(prefix=request.name):
            if sub_name not in self._target_layers:
                continue
            bound_hook = functools.partial(self._capture_hook, layer_name=sub_name)
            handle = sub_module.register_forward_hook(bound_hook)
            self._hook_handles[sub_name] = handle

    def postprocess(self, request: BatchProcessRequest) -> None:
        ctx = get_current_context()
        keys_to_remove = [k for k in self._hook_handles if k == request.name or k.startswith(request.name + ".")]
        for k in keys_to_remove:
            handle = self._hook_handles.pop(k, None)
            if handle is not None:
                handle.remove()
            if k in self._activations:
                act = self._activations.pop(k)
                if ctx is not None:
                    ctx[k].state[self.config.state_key] = act
                    self._collected_layers.append(k)
        # 防御性清理：丢弃未归入任何 hook 的残留激活
        self._activations.clear()

    def post_run(self) -> None:
        self._logger.info(
            "ActivationCollector post_run: %d layers collected into context (state_key=%s).",
            len(self._collected_layers),
            self.config.state_key,
        )
        if not self._collected_layers:
            self._logger.warning(
                "No activations collected. This may be caused by empty calibration data "
                "or incompatible patterns with the model structure."
            )

    def get_collected_layers(self) -> List[str]:
        """返回已采集激活的层名列表（供测试/验收使用）。"""
        return list(self._collected_layers)

    def _capture_hook(self, module: nn.Module, inputs: Any, output: Any, layer_name: str) -> None:
        """前向 hook：捕获模块输出作为激活值。"""
        if isinstance(output, (tuple, list)):
            act = output[0]
        else:
            act = output
        if self.config.detach and torch is not None and hasattr(act, "detach"):
            act = act.detach()
        self._activations[layer_name] = act
