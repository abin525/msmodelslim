# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2025, Huawei Technologies Co., Ltd. All rights reserved.
# pylint: disable=consider-using-from-import,arguments-renamed,not-callable

import torch.nn as nn
import torch.nn.functional as F

from msmodelslim.pytorch.qat.paretoq.weight_quant import (
    WEIGHT_CLIP_INIT_AMAX,
    fake_quant_weight,
    init_weight_clip_from_weight,
)


class QuantizeLinear(nn.Linear):
    """Weight-only LSQ / ParetoQ fake-quant linear (HF-style)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        w_bits: int = 16,
        weight_layerwise: bool = False,
        weight_clip_init: str = WEIGHT_CLIP_INIT_AMAX,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(in_features, out_features, bias=bias, **factory_kwargs)
        self.w_bits = w_bits
        self.weight_layerwise = weight_layerwise
        if self.w_bits < 16:
            self.weight_clip_val = nn.Parameter(
                init_weight_clip_from_weight(self.weight, self.w_bits, weight_clip_init).to(
                    device=self.weight.device, dtype=self.weight.dtype
                )
            )

    def forward(self, input_):
        if len(self.weight.size()) != 2:
            raise RuntimeError("QuantizeLinear expects 2D weight")
        if self.w_bits >= 16:
            weight = self.weight
        else:
            weight = fake_quant_weight(
                self.weight,
                self.weight_clip_val,
                self.w_bits,
                self.weight_layerwise,
            ).to(input_.dtype)
        return F.linear(input_, weight, self.bias)
