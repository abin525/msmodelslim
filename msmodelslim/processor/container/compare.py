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
from torch import nn

from msmodelslim.ir.qal import QABCRegistry
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.logging import get_logger


class CompareProcessorConfig(AutoProcessorConfig):
    type: Literal["compare"]
    inner: Dict[str, Any]


@QABCRegistry.register(dispatch_key=CompareProcessorConfig, abc_class=AutoSessionProcessor)
class CompareProcessor(AutoSessionProcessor):
    """Wrap a quantization processor and compare float vs processed forward outputs.

    Defers float-output capture to the inner processor.  After the inner
    processor's ``postprocess`` finishes (weights have been smoothed /
    quantized), runs one forward pass and logs MSE / L1 vs the float
    baseline captured by the inner processor.
    """

    def __init__(
        self,
        model: nn.Module,
        config: CompareProcessorConfig,
        adapter: Optional[object] = None,
    ):
        super().__init__(model)
        inner_config = AutoProcessorConfig.model_validate(config.inner)
        self.inner = AutoSessionProcessor.from_config(model, inner_config, adapter)
        self._float_outputs: Optional[List[torch.Tensor]] = None
        self._block_name: str = ""

    def __repr__(self) -> str:
        return f"CompareProcessor({self.inner})"

    @staticmethod
    def _run_block_forward(module: nn.Module, datas) -> List[torch.Tensor]:
        outputs = []
        with torch.no_grad():
            for data in datas:
                args, kwargs = data
                if args or kwargs:
                    out = module(*args, **kwargs)
                    if isinstance(out, torch.Tensor):
                        outputs.append(out.detach().cpu())
                    elif isinstance(out, (tuple, list)):
                        outputs.append(tuple(o.detach().cpu() if isinstance(o, torch.Tensor) else o for o in out))
        return outputs

    @staticmethod
    def _compare_outputs(
        tag: str,
        block_name: str,
        float_outs: List[torch.Tensor],
        quant_outs: List[torch.Tensor],
    ) -> None:
        for i, (f, q) in enumerate(zip(float_outs, quant_outs)):
            if isinstance(f, tuple) or isinstance(q, tuple):
                continue
            mse = ((f - q) ** 2).mean().item()
            l1 = (f - q).abs().mean().item()
            max_diff = (f - q).abs().max().item()
            rel_mse = mse / (f.pow(2).mean().item() + 1e-10)
            get_logger().info(
                "[Compare] %s %s sample %d: MSE=%.4e L1=%.4e max_diff=%.4e rel_MSE=%.4e",
                tag,
                block_name,
                i,
                mse,
                l1,
                max_diff,
                rel_mse,
            )

    def preprocess(self, request: BatchProcessRequest) -> None:
        self._block_name = request.name
        self.inner.preprocess(request)

    def process(self, request: BatchProcessRequest) -> None:
        self.inner.process(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        float_outs = getattr(self.inner, "float_output", None)
        self.inner.postprocess(request)

        if float_outs is not None:
            self._do_compare(request, float_outs)
        else:
            get_logger().debug("[Compare] %s: inner processor has no float_output, skip", self._block_name)

    def _do_compare(self, request: BatchProcessRequest, float_outs: List[torch.Tensor]) -> None:
        orig_device = next(request.module.parameters()).device
        try:
            module_cpu = request.module.cpu()
            datas_cpu = []
            for args, kwargs in request.datas:
                args_cpu = tuple(a.cpu() if isinstance(a, torch.Tensor) else a for a in args)
                kwargs_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}
                datas_cpu.append((args_cpu, kwargs_cpu))
            quant_outs = self._run_block_forward(module_cpu, datas_cpu)
            self._compare_outputs("after", self._block_name, float_outs, quant_outs)
        finally:
            if str(orig_device) != "cpu":
                request.module.to(orig_device)

    def pre_run(self) -> None:
        self.inner.pre_run()

    def post_run(self) -> None:
        self.inner.post_run()

    def is_data_free(self) -> bool:
        return self.inner.is_data_free()

    def need_kv_cache(self):
        return self.inner.need_kv_cache()

    def support_distributed(self) -> bool:
        return self.inner.support_distributed()
