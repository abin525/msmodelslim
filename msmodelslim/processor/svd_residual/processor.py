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

from typing import List, Optional, Literal

from pydantic import Field, ConfigDict
import torch
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.processor.svd_residual.svd_decomposer import LayerSVDDecomposer
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.logging import get_logger, logger_setter


class SVDResidualProcessorConfig(AutoProcessorConfig):
    type: Literal["svd_res"] = "svd_res"
    rank: Literal[16, 32, 64] = Field(default=32, description="低秩分解的秩，可选值为16/32/64")
    include: List[str] = Field(default_factory=lambda: ["*"], description="包含的模块名称")
    exclude: List[str] = Field(default_factory=lambda: [], description="排除的模块名称")

    model_config = ConfigDict(extra="forbid")


def _warning_unmatched_pattern(name: str, config_set: ConfigSet) -> None:
    unmatched_keys = config_set.unmatched_keys()
    unmatched_keys = list(filter(lambda x: x != "*", unmatched_keys))
    if unmatched_keys:
        get_logger().warning(
            f"These {name} patterns are not matched any module, please ensure this is as expected: {unmatched_keys}")


@QABCRegistry.register(dispatch_key=SVDResidualProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.svd_residual")
class SVDResidualProcessor(AutoSessionProcessor):
    def __init__(
            self,
            model: nn.Module,
            config: SVDResidualProcessorConfig,
            adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self.include = ConfigSet(config.include)
        self.exclude = ConfigSet(config.exclude)
        self.layer_svd_decomposer = LayerSVDDecomposer(self.config, self.include, self.exclude)

    def is_data_free(self) -> bool:
        """只处理低秩分解无需校准集"""
        return True

    def post_run(self) -> None:
        _warning_unmatched_pattern("include", self.include)
        _warning_unmatched_pattern("exclude", self.exclude)

    def process(self, request: BatchProcessRequest) -> None:
        self.layer_svd_decomposer.decompose(request.name, request.module)

    def postprocess(self, request: BatchProcessRequest) -> None:
        self.set_hook_ir(request.module)

    @torch.no_grad()
    def set_hook_ir(self, block: torch.nn.Module) -> None:
        for name, child in list(block.named_children()):
            if isinstance(child, nn.Linear):
                # 仅当同时存在有效 L1、L2 时才注册 hook
                L1 = getattr(child, "L1", None)
                L2 = getattr(child, "L2", None)
                if L1 is None or L2 is None:
                    continue

                hook_ir = qir.SVDResidualHookIR(L1, L2)
                hook_handle = child.register_forward_pre_hook(hook_ir)
                hook_ir.set_hook_handle(hook_handle)

                block._modules[name] = child
            else:
                self.set_hook_ir(child)
