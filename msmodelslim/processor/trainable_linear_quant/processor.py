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

from typing import Dict, List, Optional

import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.ir.qal import QABCRegistry
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger, logger_setter

from .api import TrainableLinearQuantProcessorConfig
from .core.install.ops.base import operations_need_adapter_subgraph
from .bootstrap import resolve_layer_qconfigs
from .pipeline.finalize import finalize_block
from .pipeline.runtime import (
    BlockForwardCapture,
    BlockOutput,
    BlockTLQContext,
    ForwardCapturePolicy,
    TLQBlockDataHandler,
    get_tlq_block_handler,
)
from .pipeline.setup import BlockSetup
from .pipeline.train_block import build_training_context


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
        for _, param in self.model.named_parameters():
            param.requires_grad_(False)

        if operations_need_adapter_subgraph(self._train_operation_configs):
            self._global_adapter_configs = self._load_global_adapter_configs()
        else:
            self._global_adapter_configs = []
        self.layer_qconfigs, supported_layer_count = resolve_layer_qconfigs(
            self.model, self.config.strategies
        )
        get_logger().info(
            "TLQ strategies resolved: %d/%d layers configured from %d strategies",
            len(self.layer_qconfigs),
            supported_layer_count,
            len(self.config.strategies),
        )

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

    def preprocess(self, request: BatchProcessRequest) -> None:
        param_device = next(request.module.parameters()).device

        ctx = BlockTLQContext(
            block_name=request.name,
            device=param_device,
        )
        teacher_outputs = self._forward_capture.capture_and_cleanup(
            request,
            policy=ForwardCapturePolicy.preprocess_default(),
        )
        ctx.teacher_outputs = teacher_outputs
        get_logger().info(
            "block %s: captured %d float teacher outputs",
            request.name,
            len(ctx.teacher_outputs),
        )

        with torch.device(device=param_device):
            ctx.wrappers_by_path = self._block_setup.wrap_linears(
                request.name, request.module
            )
            ctx.ops = self._block_setup.install_ops(
                request.name, request.module, ctx.wrappers_by_path
            )
        BlockForwardCapture._log_npu_mem("AFTER_WRAPPING")

        self._sessions[request.name] = ctx

    def process(self, request: BatchProcessRequest) -> None:
        ctx = self._get_session(request.name)

        if self._propagation_outputs is not None:
            get_logger().debug(
                "block %s: injecting quantized input from previous layer",
                request.name,
            )
            self._handler.propagate_outputs_to_inputs(
                request.datas,
                self._propagation_outputs,
            )

        BlockForwardCapture._log_npu_mem("BEFORE_TRAINING")
        training = build_training_context(ctx, self.train_config, self._handler)
        all_datas = request.datas
        get_logger().info(
            "block %s: starting TLQ training (%d iters, %d samples)",
            request.name,
            self.train_config.iters,
            len(all_datas),
        )
        ctx.train_result = training.trainer.train_block(
            block=request.module,
            all_datas=all_datas,
            float_output=ctx.teacher_outputs,
            device=ctx.device,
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
            self._propagation_outputs = self._forward_capture.capture_to_request(
                request,
                policy=ForwardCapturePolicy.quanted_input_default(),
            )
            get_logger().debug(
                "block %s: generated %d quantized outputs for next layer",
                request.name,
                len(self._propagation_outputs),
            )

        get_logger().debug(
            "block %s: applying best parameters and unwrapping",
            request.name,
        )
        with torch.no_grad(), torch.device(device=ctx.device):
            finalize_block(
                request.name,
                request.module,
                ctx,
                model=self.model,
            )

        self._assign_request_outputs(request, ctx)
        ctx.release()
        self._sessions.pop(request.name, None)
        get_logger().debug("block %s: released TLQ session", request.name)

    def post_run(self) -> None:
        self._sessions.clear()
        self._propagation_outputs = None
        self.layer_qconfigs = {}
        self._block_setup = None

    def _assign_request_outputs(
        self,
        request: BatchProcessRequest,
        ctx: BlockTLQContext,
    ) -> None:
        if self.config.enable_quanted_input:
            if self._propagation_outputs is None:
                raise RuntimeError(
                    f"block {request.name!r}: enable_quanted_input requires propagation outputs"
                )
            request.outputs = self._handler.restore_request_outputs(
                self._propagation_outputs
            )
        else:
            request.outputs = self._handler.restore_request_outputs(ctx.teacher_outputs)

    def _load_global_adapter_configs(self) -> list:
        action = (
            "When trainable_smooth (or another subgraph op) is enabled, provide a model "
            "adapter with get_adapter_config_for_subgraph returning a non-empty List[AdapterConfig]"
        )
        adapter = self.adapter
        if adapter is None or not hasattr(adapter, "get_adapter_config_for_subgraph"):
            raise SchemaValidateError(
                "subgraph TLQ operations require get_adapter_config_for_subgraph on the model adapter",
                action=action,
            )
        configs = adapter.get_adapter_config_for_subgraph()
        if not isinstance(configs, list) or not configs:
            got = "empty list" if isinstance(configs, list) else type(configs).__name__
            raise SchemaValidateError(
                f"get_adapter_config_for_subgraph must return a non-empty list, got {got}",
                action=action,
            )
        return configs

    def _get_session(self, block_name: str) -> BlockTLQContext:
        ctx = self._sessions.get(block_name)
        if ctx is None:
            raise RuntimeError(
                f"no TLQ session for block {block_name!r}; run preprocess first"
            )
        return ctx
