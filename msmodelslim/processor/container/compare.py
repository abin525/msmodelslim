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
    quarot: bool = False


@QABCRegistry.register(dispatch_key=CompareProcessorConfig, abc_class=AutoSessionProcessor)
class CompareProcessor(AutoSessionProcessor):
    """Wrap a quantization processor and compare float vs quantized forward outputs.

    Flow:
      1. preprocess  — run float forward (inner hasn't modified module yet),
                       save outputs to CPU as baseline.
      2. process     — delegate to inner processor (quantization happens here).
      3. postprocess — inner processor finishes; run quantized forward on the
                       original device (no .cpu() move), then compare vs baseline.

    When ``quarot=True``, the float baseline is also rotated using the QuaRot
    rotation matrix (from adapter's ``get_online_rotation_configs``) so the
    comparison isolates quantization error from rotation error.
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
        self._orig_device: Optional[torch.device] = None
        self._block_name: str = ""
        self._quarot = config.quarot
        self._adapter = adapter

    def __repr__(self) -> str:
        return f"CompareProcessor({self.inner})"

    @staticmethod
    def _capture_float_outputs(module: nn.Module, datas) -> List[torch.Tensor]:
        """Run float forward and capture outputs on CPU (detached)."""
        outputs = []
        with torch.no_grad():
            for data in datas:
                args, kwargs = data
                if args or kwargs:
                    out = module(*args, **kwargs)
                    if isinstance(out, torch.Tensor):
                        outputs.append(out.detach().cpu())
                    elif isinstance(out, (tuple, list)):
                        outputs.append(
                            tuple(o.detach().cpu() if isinstance(o, torch.Tensor) else o for o in out)
                        )
        return outputs

    @staticmethod
    def _capture_quant_outputs(module: nn.Module, datas) -> List[torch.Tensor]:
        """Run quantized forward and capture outputs (keep on original device)."""
        outputs = []
        with torch.no_grad():
            for data in datas:
                args, kwargs = data
                if args or kwargs:
                    out = module(*args, **kwargs)
                    if isinstance(out, torch.Tensor):
                        outputs.append(out)
                    elif isinstance(out, (tuple, list)):
                        outputs.append(tuple(o if isinstance(o, torch.Tensor) else o for o in out))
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
            f_cpu = f.float().cpu() if f.device.type != "cpu" else f.float()
            q_cpu = q.float().cpu() if q.device.type != "cpu" else q.float()
            diff = f_cpu - q_cpu
            mse = (diff ** 2).mean().item()
            l1 = diff.abs().mean().item()
            max_diff = diff.abs().max().item()
            rel_mse = mse / (f_cpu.pow(2).mean().item() + 1e-10)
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

    def _apply_quarot_rotation(self, outputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """Apply fixed Hadamard rotation to float baseline for fair QuaRot comparison.

        QuaRot applies a fixed Hadamard transform on the hidden dimension;
        the float baseline must see the same rotation so the comparison with
        quantized+rotated output isolates only the quantization error.
        """
        if not self._quarot:
            return outputs
        dim = outputs[0].shape[-1] if outputs and isinstance(outputs[0], torch.Tensor) else None
        if dim is None:
            return outputs
        # Build normalized Hadamard matrix: H @ H^T = I
        H = torch.empty(dim, dim, dtype=torch.bfloat16)
        for i in range(dim):
            for j in range(dim):
                H[i, j] = 1.0 if (i & j).bit_count() % 2 == 0 else -1.0
        H = H / torch.tensor(dim, dtype=torch.float32).sqrt()
        rotated = []
        for out in outputs:
            if isinstance(out, torch.Tensor):
                rotated.append((out @ H.to(out.device)).detach().cpu())
            else:
                rotated.append(out)
        get_logger().info("[Compare] %s: applied Hadamard rotation (dim=%d)", self._block_name, dim)
        return rotated

    def preprocess(self, request: BatchProcessRequest) -> None:
        self._block_name = request.name
        self._orig_device = next(request.module.parameters()).device

        # Capture float output BEFORE inner processor modifies the module
        if request.datas:
            get_logger().info("[Compare] %s: capturing float baseline on CPU", self._block_name)
            linear_before = len([m for m in request.module.modules() if isinstance(m, nn.Linear)])
            self._float_outputs = self._capture_float_outputs(request.module, request.datas)
            linear_after = len([m for m in request.module.modules() if isinstance(m, nn.Linear)])
            if linear_before != linear_after:
                get_logger().warning("[Compare] %s: Linear count changed after capture: %d→%d", self._block_name, linear_before, linear_after)
            if self._quarot:
                self._float_outputs = self._apply_quarot_rotation(self._float_outputs)
        else:
            self._float_outputs = None

        self.inner.preprocess(request)

    def process(self, request: BatchProcessRequest) -> None:
        self.inner.process(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        try:
            self.inner.postprocess(request)
        except Exception as e:
            import traceback
            get_logger().error("[Compare] %s: inner postprocess failed\n%s", self._block_name, traceback.format_exc())
            raise

        if self._float_outputs is not None and request.datas:
            self._do_compare(request)
        else:
            get_logger().debug("[Compare] %s: no float baseline or no datas, skip", self._block_name)

    def _do_compare(self, request: BatchProcessRequest) -> None:
        """Run quantized forward (stay on original device) and compare vs float baseline."""
        try:
            quant_outs = self._capture_quant_outputs(request.module, request.datas)
        except Exception as e:
            import traceback
            mod = request.module
            dev = next(mod.parameters()).device if list(mod.parameters()) else "no_params"
            get_logger().error(
                "[Compare] %s: quant forward failed on %s. module=%s\n%s",
                self._block_name, dev, type(mod).__name__,
                traceback.format_exc(),
            )
            raise
        self._compare_outputs("after", self._block_name, self._float_outputs, quant_outs)
        self._float_outputs = None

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
