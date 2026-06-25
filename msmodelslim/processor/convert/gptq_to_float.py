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

IR edge: GPTQ_INT4 -> FLOAT (bf16 ``nn.Linear``).

Supports AutoGPTQ / GPTQModel safetensors layout: ``qweight`` / ``scales`` /
optional ``qzeros`` (asymmetric) and ``g_idx`` (act-order).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from msmodelslim.core.quant_service.modelslim_convert.virtual_module import ModelFreeLinear
from msmodelslim.core.convert.protocol import ConvertContext
from msmodelslim.core.convert.types import IRKind, LossLevel
from msmodelslim.processor.convert.base import BaseConvertProcessor
from msmodelslim.processor.convert.kernels.gptq_int4 import gptq_dequant_to_linear_weight, resolve_gptq_symmetric


class GptqInt4ToFloatProcessor(BaseConvertProcessor):
    name = "GptqInt4ToFloatProcessor"
    src_ir = IRKind.GPTQ_INT4
    dst_ir = IRKind.FLOAT
    loss_level = LossLevel.LOSSLESS.value

    def transform(self, module: nn.Module, context: ConvertContext) -> nn.Module:
        if not isinstance(module, ModelFreeLinear):
            return module
        if not module.lazy_initialized:
            module.lazy_init(context.reader, device="cpu")

        qweight = module._buffers.get("qweight")
        scales = module._buffers.get("scales")
        if qweight is None or scales is None:
            return module

        quant_cfg = _load_quantization_config(context)
        bits = int(quant_cfg.get("bits", 4))
        sym = resolve_gptq_symmetric(quant_cfg)
        qzeros = module._buffers.get("qzeros")
        g_idx = module._buffers.get("g_idx")

        if not sym and qzeros is None:
            return module
        if sym:
            qzeros = None

        weight_bf16 = gptq_dequant_to_linear_weight(
            qweight,
            scales,
            bits=bits,
            sym=sym,
            qzeros=qzeros,
            g_idx=g_idx,
            quant_cfg=quant_cfg,
        ).to(torch.bfloat16)

        bias = getattr(module, "bias", None)
        out = nn.Linear(weight_bf16.shape[1], weight_bf16.shape[0], bias=bias is not None)
        out.weight = nn.Parameter(weight_bf16, requires_grad=False)
        if bias is not None:
            out.bias = nn.Parameter(bias.detach().to(torch.bfloat16), requires_grad=False)
        return out


def _load_quantization_config(context: ConvertContext) -> dict:
    cfg_path = Path(context.config.model_path) / "config.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8")).get("quantization_config") or {}
    return {}
