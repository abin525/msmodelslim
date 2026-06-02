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

from typing import Optional

import torch

import msmodelslim.ir as qir
from msmodelslim.ir.api import calculate_qparam, quantize, dequantize
from msmodelslim.ir.qal import QABCRegistry, QStorage, QParam, QScope, QDType
from msmodelslim.core.observer import MsMinMaxBlockObserver, MinMaxBlockObserverConfig
from msmodelslim.utils.exception import SpecError, SchemaValidateError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.ir.utils import reshape_to_blocks, undo_reshape_to_blocks
from ..base import AutoWeightQuantizer, QConfig


def ceil_x_qparam(
    min_val: torch.Tensor,
    max_val: torch.Tensor,
    ceil_x_value: float,
    q_dtype: QDType,
    q_scope: QScope,
    symmetric: bool,
    axes: object,
) -> QParam:
    """Compute quantization param with ceil_x applied to max_val."""
    max_val = torch.ceil(max_val / ceil_x_value) * ceil_x_value
    return calculate_qparam(
        min_val=min_val,
        max_val=max_val,
        q_dtype=q_dtype,
        q_scope=q_scope,
        symmetric=symmetric,
        axes=axes,
    )


def ceil_x_search_best(
    weight_value: torch.Tensor,
    min_val: torch.Tensor,
    max_val: torch.Tensor,
    q_dtype: QDType,
    q_scope: QScope,
    symmetric: bool,
    axes: object,
    search_min: float = 6.0,
    search_max: float = 12.0,
    search_step: float = 0.25,
) -> float:
    """Search for the best ceil_x_value that minimizes MSE in the given range."""
    mx_finfo = q_dtype.mx_finfo
    man_shift_bit = mx_finfo.mbits - 2
    fp_val_max = min(
        2**mx_finfo.emax * float(2 ** (man_shift_bit + 1) - 1) / 2**man_shift_bit, 1e38
    )
    eps = 9.6e-7

    num_steps = int(round((search_max - search_min) / search_step)) + 1
    candidates = [search_min + i * search_step for i in range(num_steps)]

    best_mse = float("inf")
    best_value = search_min

    inp_f32 = weight_value.to(torch.float32)
    orig_abs = torch.abs(inp_f32)
    orig_sign = torch.sign(inp_f32)

    for value in candidates:
        max_val_ceil = torch.ceil(max_val / value) * value
        q_param = calculate_qparam(
            min_val=min_val,
            max_val=max_val_ceil,
            q_dtype=q_dtype,
            q_scope=q_scope,
            symmetric=symmetric,
            axes=axes,
        )
        shared_exp = q_param.ext["scale"]

        # mxfp4 quantize: x_unsigned / 2^shared_exp → private_exp → mantissa → fp_value
        x_biased = orig_abs / torch.exp2(shared_exp)
        private_exp = torch.floor(torch.log2(x_biased + eps))
        min_exp = -(2 ** (mx_finfo.ebits - 1)) + 2
        private_exp = torch.clip(private_exp, min_exp, mx_finfo.emax)

        mant_lshifted = x_biased / (2**private_exp) * (2**man_shift_bit)
        mant_trunc = torch.floor(mant_lshifted + 0.5)
        fp_value = mant_trunc / (2**man_shift_bit) * (2**private_exp)
        fp_value = torch.clip(fp_value, -fp_val_max, fp_val_max)

        # nan handling
        ind_nan = shared_exp < -127
        fp_value[torch.broadcast_to(ind_nan, fp_value.shape)] = 0

        # mxfp4 dequantize: multiply by 2^shared_exp
        recon = orig_sign * fp_value * torch.exp2(shared_exp)

        mse = ((weight_value - recon) ** 2).mean().item()

        if mse < best_mse:
            best_mse = mse
            best_value = value

    get_logger().info(
        "ceil_x search: best value=%.2f (MSE=%.8f), range=[%.1f, %.1f] step=%.2f",
        best_value,
        best_mse,
        search_min,
        search_max,
        search_step,
    )
    return best_value


@QABCRegistry.multi_register(
    dispatch_key=[
        (qir.mxfp4_per_block_sym, "ceil_x"),
    ],
    abc_type=AutoWeightQuantizer,
)
@logger_setter()
class MXWeightPerBlockCeilX(AutoWeightQuantizer):
    def __init__(self, config: QConfig):
        super().__init__()

        if config.dtype != QDType.MXFP4:
            raise SpecError(
                f"ceil_x only supports MXFP4, got {config.dtype}",
                action="Please use dtype: mxfp4 for ceil_x method",
            )

        self.config = config

        self.raw_axes = config.ext.get("axes", -1)
        if not isinstance(self.raw_axes, (int, list)):
            raise SchemaValidateError(
                f"Invalid value for 'axes': {self.raw_axes}. Expected int or list[int]."
            )
        self.block_size = config.dtype.mx_finfo.block_size

        # ceil_x value: max_val is rounded up to the nearest multiple of this value
        self.ceil_x_value = config.ext.get("ceil_x_value", 6.0)

        # observer for computing min/max per block
        minmax_config = MinMaxBlockObserverConfig(axes=self.raw_axes)
        self.minmax_block_observer = MsMinMaxBlockObserver(minmax_config)

        self.weight: Optional[QStorage] = None
        self.w_q_param: Optional[QParam] = None
        self.w_q_storage: Optional[QStorage] = None
        self.w_q_storage_orig: Optional[QStorage] = None
        self.axes: list = []
        self._orig_shape = None
        self._padded_shape = None
        self.is_quantized = False

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.weight is None:
            raise SpecError("No weight was set", action="please call init_weight first")

        if not self.is_quantized:
            self._quantize()
            self.is_quantized = True

        dequant_value = dequantize(self.w_q_storage, self.w_q_param).value
        dequant_value = undo_reshape_to_blocks(
            dequant_value, self._padded_shape, self._orig_shape, self.axes
        )
        return dequant_value

    def init_weight(
        self, weight: QStorage, bias: Optional[torch.Tensor] = None
    ) -> None:
        self.weight = weight

    def _quantize(self) -> None:
        weight_value = self.weight.value.detach()
        axes = self.raw_axes
        axes = [axes] if isinstance(axes, int) else axes
        axes = [x + weight_value.ndim if x < 0 else x for x in axes]

        weight_value, axes_, orig_shape, padded_shape = reshape_to_blocks(
            weight_value, axes, self.block_size
        )
        self._orig_shape = orig_shape
        self._padded_shape = padded_shape
        self.axes = axes

        shared_exp_axes = [x + 1 for x in axes_] if self.block_size > 0 else axes_
        self.minmax_block_observer.update(weight_value, shared_exp_axes=shared_exp_axes)
        min_val, max_val = self.minmax_block_observer.get_min_max()

        # ceil_x search: find best value by MSE if enabled
        if self.config.ext.get("ceil_x_search", False):
            self.ceil_x_value = ceil_x_search_best(
                weight_value,
                min_val,
                max_val,
                q_dtype=QDType(self.config.dtype),
                q_scope=QScope(self.config.scope),
                symmetric=self.config.symmetric,
                axes=self.config.ext.get("axes"),
                search_min=self.config.ext.get("ceil_x_search_min", 6.0),
                search_max=self.config.ext.get("ceil_x_search_max", 12.0),
                search_step=self.config.ext.get("ceil_x_search_step", 0.25),
            )

        self.w_q_param = ceil_x_qparam(
            min_val=min_val,
            max_val=max_val,
            ceil_x_value=self.ceil_x_value,
            q_dtype=QDType(self.config.dtype),
            q_scope=QScope(self.config.scope),
            symmetric=self.config.symmetric,
            axes=self.config.ext.get("axes"),
        )
        self.w_q_param.ext["axes"] = self.raw_axes
        self.w_q_storage = quantize(
            QStorage(QDType.FLOAT, weight_value), self.w_q_param
        )
        # keep w_q_storage in block shape for forward(); store original shape separately
        w_q_storage_orig_value = undo_reshape_to_blocks(
            self.w_q_storage.value.clone(), self._padded_shape, self._orig_shape, axes
        )
        self.w_q_storage_orig = QStorage(self.w_q_storage.dtype, w_q_storage_orig_value)
        dequant_value = dequantize(self.w_q_storage, self.w_q_param).value
        dequant_value = undo_reshape_to_blocks(
            dequant_value, self._padded_shape, self._orig_shape, axes
        )

    def get_q_storage(self) -> QStorage:
        if self.w_q_storage is None:
            _ = self.forward(None)
        return self.w_q_storage_orig

    def get_q_param(self) -> QParam:
        if self.w_q_param is None:
            _ = self.forward(None)
        return self.w_q_param

    def support_distributed(self) -> bool:
        return True

    def is_data_free(self) -> bool:
        return True
