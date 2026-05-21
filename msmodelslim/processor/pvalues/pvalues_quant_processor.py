import sys
import torch
from torch import nn
from typing import Literal, Tuple, Any
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor
from pydantic import Field
from msmodelslim.utils.logging import logger_setter
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.utils.logging import get_logger
from functools import partial
from msmodelslim.core.quantizer.base import QConfig, QDType, QScope
import msmodelslim.ir as qir
from msmodelslim.ir.qal import QParam, QABCRegistry


class PValuesQuantProcessorConfig(AutoProcessorConfig):
    type: Literal["pscale_quant"] = "pscale_quant"
    qconfig: QConfig = Field(description="量化配置")


@QABCRegistry.register(dispatch_key=PValuesQuantProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.pscale_quant")
class PValuesQuantProcessor(AutoSessionProcessor):

    def __init__(self, model: nn.Module, config: PValuesQuantProcessorConfig, _: object, **kwargs):
        super(PValuesQuantProcessor, self).__init__(model)
        del kwargs
        assert config.qconfig.dtype == QDType.INT8
        assert config.qconfig.scope in [QScope.PER_HEAD, QScope.PER_TENSOR]
        assert config.qconfig.method == 'minmax'
        self.config = config
        self.hook_handle = None
        self.max_vals = None
        self.min_vals = None
        self.val_count = 0

    def preprocess(self, request: BatchProcessRequest) -> None:
        super(PValuesQuantProcessor, self).preprocess(request)
        get_logger().info(f'Preprocess of submodule {request.name}')
        self.max_vals = None
        self.min_vals = None
        self.val_count = 0
        attn = next(iter(m for n, m in request.module.named_modules() if n == 'self_attn'), None)
        if attn is not None:
            self.hook_handle = attn.register_forward_hook(partial(PValuesQuantProcessor._fwd_hook, processor=self))

    def postprocess(self, request: BatchProcessRequest) -> None:
        super(PValuesQuantProcessor, self).postprocess(request)
        get_logger().info(f'Postprocess of submodule {request.name}')
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
        pscale_quantizer = self._create_pscale_quantizer(request.name)
        request.module.add_module(f'quantizer', pscale_quantizer)

    @staticmethod
    def _fwd_hook(_1, _2, outs: Tuple[Any], processor: 'PValuesQuantProcessor') -> None:
        del _1, _2
        if len(outs) < 2 or not isinstance(outs[1], torch.Tensor):
            get_logger().error('Attention weights are expected to be in the outputs. Possibly, it is needed to set attention implementation to "eager".')
            sys.exit(1)
        processor.handle_attention_weights(outs[1])
        torch.npu.empty_cache()

    def handle_attention_weights(self, attn_weights: torch.Tensor) -> None:
        max_vals = torch.amax(attn_weights, dim=3)
        min_vals = torch.amin(attn_weights, dim=3)
        max_vals = torch.mean(max_vals, dim=(0, 2), keepdim=False)
        min_vals = torch.mean(min_vals, dim=(0, 2), keepdim=False)
        if self.config.qconfig.scope == QScope.PER_TENSOR:
            max_vals = torch.amax(max_vals)
            min_vals = torch.amin(min_vals)
        self.max_vals = max_vals if self.val_count == 0 else self.max_vals * (self.val_count / (self.val_count + 1)) + max_vals / (self.val_count + 1)
        self.min_vals = min_vals if self.val_count == 0 else self.min_vals * (self.val_count / (self.val_count + 1)) + min_vals / (self.val_count + 1)
        self.val_count += 1

    def _create_pscale_quantizer(self, name: str) -> qir.PValuesQuant:
        get_logger().debug(f"Creating Softmax quantizer for {name}")
        x_q_scheme = self.config.qconfig.to_scheme()
        if self.config.qconfig.symmetric:
            scale = self.max_vals
            offset = torch.zeros_like(scale)
        else:
            scale = self.max_vals - self.min_vals
            offset = (self.max_vals + self.min_vals) / (scale * 2)
        x_q_param = QParam(scheme=x_q_scheme, ext={'scale': scale, 'offset': offset})
        get_logger().debug(f"Quantizer parameters: activation_scheme={x_q_scheme}")
        return qir.AutoPValuesQuant.create(x_q_param)
