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

from typing import Dict, List, Optional

import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.ir.qal import QABCRegistry
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.logging import logger_setter

from .api import TrainableLinearQuantProcessorConfig
from .pipeline.postprocess import postprocess_block, run_block_training
from .pipeline.pre_run import prepare_tlq_run
from .pipeline.preprocess import preprocess_block
from .pipeline.runtime import (
    BlockForwardCapture,
    BlockOutput,
    BlockTLQContext,
    ForwardCapturePolicy,
    TLQBlockDataHandler,
    get_tlq_block_handler,
)
from .pipeline.setup import BlockSetup


@QABCRegistry.register(dispatch_key=TrainableLinearQuantProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.trainable_linear_quant")
class TrainableLinearQuantProcessor(AutoSessionProcessor):
    def __init__(
        self,
        model: nn.Module,
        config: TrainableLinearQuantProcessorConfig,
        adapter: Optional[object] = None,
    ) -> None:
        super().__init__(model)
        self.model = model
        self.config = config
        self.adapter = adapter

        self.train_config = config.train_config
        self._train_operation_configs = list(config.operations)

        self.device = torch.device("cpu")
        self.layer_qconfigs: Dict[str, LinearQConfig] = {}

        self._sessions: Dict[str, BlockTLQContext] = {}
        self._propagation_outputs: Optional[List[BlockOutput]] = None
        self._global_adapter_configs: List = []
        self._block_setup: Optional[BlockSetup] = None
        self._handler: TLQBlockDataHandler = get_tlq_block_handler(adapter)
        self._forward_capture = BlockForwardCapture(
            self._handler,
            default_policy=ForwardCapturePolicy.preprocess_default(),
        )

    def support_distributed(self) -> bool:
        return False

    def pre_run(self) -> None:
        prepare_tlq_run(self)

    def _get_session(self, block_name: str) -> BlockTLQContext:
        ctx = self._sessions.get(block_name)
        if ctx is None:
            raise RuntimeError(
                f"no TLQ session for block {block_name!r}; run preprocess first"
            )
        return ctx

    def preprocess(self, request: BatchProcessRequest) -> None:
        preprocess_block(self, request)

    def process(self, request: BatchProcessRequest) -> None:
        run_block_training(self, request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        postprocess_block(self, request)

    def post_run(self) -> None:
        self._sessions.clear()
        self._propagation_outputs = None
        self.layer_qconfigs = {}
        self._block_setup = None
