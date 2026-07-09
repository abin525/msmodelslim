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

import torch
from torch import nn
from torch.nn import functional as F

from msmodelslim.ir.qal import QABCRegistry, QScope, QScheme, QParam, QStorage, QDType
from msmodelslim.ir.api import calculate_qparam, fake_quantize, dequantize
from msmodelslim.core.observer import MsMinMaxBlockObserver, MinMaxBlockObserverConfig
from msmodelslim.ir import AutoFakeQuantLinear
from msmodelslim.ir import mxfp8_per_block_sym
from msmodelslim.ir.utils import reshape_to_blocks, undo_reshape_to_blocks
from msmodelslim.utils.logging import logger_setter


@QABCRegistry.multi_register(dispatch_key=[(mxfp8_per_block_sym, mxfp8_per_block_sym)], abc_type=AutoFakeQuantLinear)
@logger_setter()
class W8A8MXDynamicPerBlockFakeQuantLinear(AutoFakeQuantLinear):
    def __init__(self, x_q_param: QParam, w_q_param: QParam, w_q: QStorage, bias: torch.Tensor):
        super().__init__()
        self.w_scheme = w_q_param.scheme
        self.w_mx_finfo = w_q_param.scheme.dtype.mx_finfo
        self.w_axes = w_q_param.ext.get("axes")

        self.x_scheme = x_q_param.scheme
        self.x_mx_finfo = x_q_param.scheme.dtype.mx_finfo
        self.x_axes = x_q_param.ext.get("axes")

        self.weight_scale = nn.Parameter(w_q_param.ext.get("scale"), requires_grad=False)
        self.weight_offset = nn.Parameter(w_q_param.ext.get("offset"), requires_grad=False)
        self.weight = nn.Parameter(w_q.value, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None

        # === Shape validation ===
        if self.weight.ndim != 2:
            raise ValueError(f"weight must be 2D [out, in], got {self.weight.shape}")
        out_features = self.weight.shape[0]
        if self.bias is not None and self.bias.ndim != 1:
            raise ValueError(f"bias must be 1D, got {self.bias.shape}")
        if self.bias is not None and self.bias.shape[0] != out_features:
            raise ValueError(f"bias dim 0 ({self.bias.shape[0]}) != weight dim 0 ({out_features})")
        # weight_scale: initial shape may be [out, 1] (per-channel init) or [out, n_blocks] (after training)
        if self.weight_scale.ndim not in (2, 3):
            raise ValueError(f"weight_scale must be 2D or 3D, got {self.weight_scale.shape}")
        if self.weight_scale.shape[0] != out_features:
            raise ValueError(f"weight_scale dim 0 ({self.weight_scale.shape[0]}) != weight dim 0 ({out_features})")

        minmax_config = MinMaxBlockObserverConfig(axes=self.x_axes)
        self.x_minmax_block_observer = MsMinMaxBlockObserver(minmax_config)

    def __repr__(self) -> str:
        return f"W8A8MXDynamicPerBlockFakeQuantLinear(symmetric={self.w_scheme.symmetric})"

    @classmethod
    def from_deploy_state_dict(cls, state_dict: dict[str, torch.Tensor]) -> "W8A8MXDynamicPerBlockFakeQuantLinear":
        """从 deploy 后的 state_dict 重建模块（convert 多进程回传，仅供 AscendV1 落盘）。"""
        mx_scheme = QScheme(scope=QScope.PER_BLOCK, dtype=QDType.MXFP8, symmetric=True)
        axes = -1
        x_q_param = QParam(scheme=mx_scheme, ext={"axes": axes})
        w_q_param = QParam(
            scheme=mx_scheme,
            ext={
                "axes": axes,
                "scale": state_dict["weight_scale"],
                "offset": state_dict["weight_offset"],
            },
        )
        w_q = QStorage(QDType.MXFP8, state_dict["weight"])
        bias = state_dict.get("bias")
        return cls(x_q_param, w_q_param, w_q, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        axes = self.x_axes
        if axes is None:
            axes = -1
        axes = [axes] if isinstance(axes, int) else axes
        axes = [a + x.ndim if a < 0 else a for a in axes]
        x_blk, axes_, orig_shape, padded_shape = reshape_to_blocks(x, axes, self.x_mx_finfo.block_size)
        shared_exp_axes = [x + 1 for x in axes_] if self.x_mx_finfo.block_size > 0 else axes_
        self.x_minmax_block_observer.update(x_blk, shared_exp_axes=shared_exp_axes)
        x_min_val, x_max_val = self.x_minmax_block_observer.get_min_max()
        x_q_param = calculate_qparam(
            x_min_val,
            x_max_val,
            q_dtype=self.x_scheme.dtype,
            q_scope=self.x_scheme.scope,
            symmetric=self.x_scheme.symmetric,
        )
        x_q_dq = fake_quantize(QStorage(QDType.FLOAT, x_blk), x_q_param)
        x_q_dq.value = undo_reshape_to_blocks(x_q_dq.value, padded_shape, orig_shape, axes)

        w_q_storage = QStorage(dtype=self.w_scheme.dtype, value=self.weight)
        w_axes = self.w_axes
        w_axes = [w_axes] if isinstance(w_axes, int) else w_axes
        w_axes = [a + w_q_storage.value.ndim if a < 0 else a for a in w_axes]
        w_q_storage.value, _, w_orig_shape, w_padded_shape = reshape_to_blocks(
            w_q_storage.value, w_axes, self.w_mx_finfo.block_size
        )
        # reshape_to_blocks adds an extra dim via unsqueeze (e.g., 2D → 4D).
        # TLQ training uses _reshape_blocks_last_dim (no extra dim), so
        # weight_scale has fewer dims. Squeeze trailing 1s so weight ndim
        # matches scale ndim (for dequantize broadcast compatibility).
        while w_q_storage.value.ndim > self.weight_scale.data.ndim and w_q_storage.value.shape[-1] == 1:
            w_q_storage.value = w_q_storage.value.squeeze(-1)
        # Broadcast scale to match weight dims (e.g., scale [C, B] → [C, B, 1]
        # for weight [C, B, bs]).
        w_scale_data = self.weight_scale.data
        while w_scale_data.ndim < w_q_storage.value.ndim:
            w_scale_data = w_scale_data.unsqueeze(-1)
        w_q_param = QParam(
            scheme=QScheme(scope=QScope.PER_BLOCK, dtype=QDType.MXFP8, symmetric=True),
            ext={"scale": w_scale_data},
        )
        weight_q_dq = dequantize(w_q_storage, w_q_param)
        # Unsqueeze back the extra dims for undo_reshape_to_blocks
        while weight_q_dq.value.ndim < len(w_padded_shape):
            weight_q_dq.value = weight_q_dq.value.unsqueeze(-1)
        weight_q_dq.value = undo_reshape_to_blocks(weight_q_dq.value, w_padded_shape, w_orig_shape, w_axes)

        try:
            return F.linear(x_q_dq.value, weight_q_dq.value, self.bias)
        except RuntimeError as e:
            from msmodelslim.utils.logging import get_logger
            get_logger().error(
                "[W8A8MX] forward shape mismatch: x=%s, weight=%s, bias=%s, err=%s",
                x_q_dq.value.shape, weight_q_dq.value.shape,
                self.bias.shape if self.bias is not None else None, e,
            )
            raise
