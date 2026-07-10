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

from msmodelslim.ir.qal import QABCRegistry
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.logging import logger_setter, get_logger

from .config import StrategyResolver, TrainableLinearQuantProcessorConfig
from .phases import BlockFinalizer, BlockSetup
from .phases.training import build_training_context
from .session import (
    BlockForwardCapture,
    BlockOutput,
    BlockTLQContext,
    ForwardCapturePolicy,
    TLQBlockDataHandler,
    get_tlq_block_handler,
)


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
        self.layer_qconfigs = StrategyResolver(model, config.strategies).resolve()

        self._sessions: Dict[str, BlockTLQContext] = {}
        self._propagation_outputs: Optional[List[BlockOutput]] = None
        self._global_adapter_configs: List = []
        self._block_setup: Optional[BlockSetup] = None
        self._block_finalizer: Optional[BlockFinalizer] = None
        self._handler: TLQBlockDataHandler = get_tlq_block_handler(adapter)
        self._forward_capture = BlockForwardCapture(
            self._handler,
            default_policy=ForwardCapturePolicy.preprocess_default(),
        )
    def support_distributed(self) -> bool:
        return False

    def pre_run(self) -> None:
        for n, m in self.model.named_parameters():
            m.requires_grad_(False)
        self._global_adapter_configs = self._load_global_adapter_configs()
        self._block_setup = BlockSetup(
            model=self.model,
            operation_configs=self._train_operation_configs,
            layer_qconfigs=self.layer_qconfigs,
            train_with_act_quant=self.config.train_with_act_quant,
            global_adapter_configs=self._global_adapter_configs,
            adapter=self.adapter,
            strict_op_install=self.config.strict_op_install,
        )
        get_logger().debug(
            "Loaded %d global adapter subgraph configs",
            len(self._global_adapter_configs),
        )

    def _load_global_adapter_configs(self) -> List:
        if self.adapter is None or not hasattr(self.adapter, "get_adapter_config_for_subgraph"):
            return []
        raw = self.adapter.get_adapter_config_for_subgraph()
        return raw if isinstance(raw, list) else []

    def _get_session(self, block_name: str) -> BlockTLQContext:
        ctx = self._sessions.get(block_name)
        if ctx is None:
            raise RuntimeError(
                f"no TLQ session for block {block_name!r}; run preprocess first"
            )
        return ctx

    def preprocess(self, request: BatchProcessRequest) -> None:
        param_device = next(request.module.parameters()).device
        self.device = str(param_device)
        self._block_finalizer = BlockFinalizer(self.device)

        ctx = BlockTLQContext(
            block_name=request.name,
            device=torch.device(param_device),
        )
        with torch.no_grad():
            teacher_outputs = self._forward_capture.capture_and_cleanup(
                request,
                policy=ForwardCapturePolicy.preprocess_default(),
            )
        ctx.teacher_outputs = teacher_outputs
        ctx.pipeline_outputs = list(teacher_outputs)
        get_logger().info(
            "block %s: captured %d float teacher outputs",
            request.name,
            len(ctx.teacher_outputs),
        )

        with torch.device(device=self.device):
            if self._block_setup is None:
                raise RuntimeError("BlockSetup not initialized; run pre_run first")
            self._block_setup.setup_block(request.name, request.module, ctx)

        self._sessions[request.name] = ctx
        BlockForwardCapture._log_npu_mem("AFTER_WRAPPING")

    def process(self, request: BatchProcessRequest) -> None:
        BlockForwardCapture._log_npu_mem("BEFORE_TRAINING")
        ctx = self._get_session(request.name)
        training = build_training_context(ctx, self.train_config, self._handler)

        all_datas = request.datas
        get_logger().info(
            "block %s: starting TLQ training (%d iters, %d samples)",
            request.name,
            self.train_config.iters,
            len(all_datas),
        )

        if self._propagation_outputs is not None:
            get_logger().debug(
                "block %s: injecting quantized input from previous layer",
                request.name,
            )
            self._handler.propagate_outputs_to_inputs(
                request.datas,
                self._propagation_outputs,
            )

        ctx.train_result = training.trainer.train_block(
            block=request.module,
            all_datas=all_datas,
            float_output=ctx.teacher_outputs,
            device=self.device,
            optimizer_param_groups=training.optimizer_param_groups,
            tlq_ops=training.tlq_ops,
            block_name=request.name,
        )

    def postprocess(self, request: BatchProcessRequest) -> None:
        ctx = self._get_session(request.name)

        if self._propagation_outputs is not None:
            get_logger().debug(
                "block %s: replacing input with quantized output from previous layer",
                request.name,
            )
            self._handler.propagate_outputs_to_inputs(request.datas, self._propagation_outputs)

        if self.config.enable_quanted_input:
            get_logger().debug(
                "block %s: running forward pass with quantized input",
                request.name,
            )
            with torch.no_grad():
                quant_outputs = self._forward_capture.capture(
                    request,
                    policy=ForwardCapturePolicy.quanted_input_default(),
                )
            # 仅保留 detached hidden，避免持有完整 forward 输出与 autograd 图（对齐 autoround）
            self._propagation_outputs = [
                self._handler.propagation_hidden(o) for o in quant_outputs
            ]
            get_logger().debug(
                "block %s: generated %d quantized outputs for next layer",
                request.name,
                len(self._propagation_outputs),
            )

        get_logger().debug(
            "block %s: applying best parameters and unwrapping",
            request.name,
        )
        if self._block_finalizer is None:
            self._block_finalizer = BlockFinalizer(self.device)
        with torch.no_grad(), torch.device(device=self.device):
            self._block_finalizer.finalize(request.name, request.module, ctx)

        request.outputs = self._handler.restore_request_outputs(ctx.pipeline_outputs)

    def post_run(self) -> None:
        self._sessions.clear()
        self._propagation_outputs = None
        self._block_setup = None
        self._block_finalizer = None
