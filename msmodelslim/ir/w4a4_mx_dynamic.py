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
from torch import nn as nn
from torch.nn import functional as F

from msmodelslim.ir.api import calculate_qparam, fake_quantize, dequantize
from msmodelslim.ir.qal import QABCRegistry, QScope, QScheme,  QParam, QStorage, QDType
from msmodelslim.ir import AutoFakeQuantLinear
from msmodelslim.utils.logging import logger_setter

from msmodelslim.ir import mxfp4_per_block_sym, mxfp4_dual_scale_sym
from msmodelslim.core.observer import MsMinMaxBlockObserver, MinMaxBlockObserverConfig

from msmodelslim.ir.utils import reshape_to_blocks, undo_reshape_to_blocks, with_blocks, FP4_MAX_NORMAL


@QABCRegistry.multi_register(
    dispatch_key=[
        (mxfp4_per_block_sym, mxfp4_per_block_sym)
    ],
    abc_type=AutoFakeQuantLinear
)
@logger_setter()
class W4A4MXDynamicPerBlockFakeQuantLinear(AutoFakeQuantLinear):

    def __init__(
            self,
            x_q_param: QParam,
            w_q_param: QParam,
            w_q: QStorage,
            bias: torch.Tensor
    ):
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

        minmax_config = MinMaxBlockObserverConfig(axes=self.x_axes)
        self.x_minmax_block_observer = MsMinMaxBlockObserver(minmax_config)
    def __repr__(self) -> str:
        return f"W4A4MXDynamicPerBlockFakeQuantLinear(symmetric={self.w_scheme.symmetric})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        axes = self.x_axes
        axes = [axes] if isinstance(axes, int) else axes
        axes = [a + x.ndim if a < 0 else a for a in axes]
        x, axes_, orig_shape, padded_shape = reshape_to_blocks(x, axes, self.x_mx_finfo.block_size)
        shared_exp_axes = [x + 1 for x in axes_] if self.x_mx_finfo.block_size > 0 else axes_
        self.x_minmax_block_observer.update(x, shared_exp_axes=shared_exp_axes)
        x_min_val, x_max_val = self.x_minmax_block_observer.get_min_max()
        x_q_param = calculate_qparam(
            x_min_val, x_max_val,
            q_dtype=self.x_scheme.dtype,
            q_scope=self.x_scheme.scope,
            symmetric=self.x_scheme.symmetric
        )
        x_q_dq = fake_quantize(QStorage(QDType.FLOAT, x), x_q_param)
        x_q_dq.value = undo_reshape_to_blocks(x_q_dq.value, padded_shape, orig_shape, axes)

        w_q_storage = QStorage(dtype=self.w_scheme.dtype, value=self.weight)
        axes = self.w_axes
        axes = [axes] if isinstance(axes, int) else axes
        axes = [a + w_q_storage.value.ndim if a < 0 else a for a in axes]
        w_q_storage.value, _, w_orig_shape, w_padded_shape = reshape_to_blocks(
            w_q_storage.value, axes, self.w_mx_finfo.block_size
        )
        w_q_param = QParam(scheme=QScheme(scope=QScope.PER_BLOCK, dtype=QDType.MXFP4, symmetric=True),
                           ext={"scale": self.weight_scale.data})
        weight_q_dq = dequantize(w_q_storage, w_q_param)
        weight_q_dq.value = undo_reshape_to_blocks(weight_q_dq.value, w_padded_shape, w_orig_shape, axes)

        return F.linear(x_q_dq.value, weight_q_dq.value, self.bias)





@QABCRegistry.multi_register(
    dispatch_key=[
        (mxfp4_dual_scale_sym, mxfp4_dual_scale_sym)
    ],
    abc_type=AutoFakeQuantLinear
)
@logger_setter()
class W4A4MXDynamicDualScaleFakeQuantLinear(AutoFakeQuantLinear):
    """TODO: 此处实现 DUAL_SCALE 伪量化逻辑"""
    def __init__(
            self,
            x_q_param: QParam,
            w_q_param: QParam,
            w_q: QStorage,
            bias: torch.Tensor
    ):
        super().__init__()
        self.w_scheme = w_q_param.scheme
        self.w_inner_block_size = w_q_param.scheme.dtype.mx_finfo.block_size
        self.w_axes = w_q_param.ext.get("axes")
        self.w_dual_block_size = w_q_param.ext.get("dual_block_size")

        self.x_scheme = x_q_param.scheme
        self.x_inner_block_size = x_q_param.scheme.dtype.mx_finfo.block_size
        self.x_axes = x_q_param.ext.get("axes")
        self.x_dual_block_size = x_q_param.ext.get("dual_block_size")

        self.inner_w_q_param = QParam(
            scheme=QScheme(
                dtype=self.w_scheme.dtype,
                scope=QScope.PER_BLOCK,
                symmetric=self.w_scheme.symmetric,
            ),
            ext={
                "scale": w_q_param.ext.get("scale"),
                "offset": w_q_param.ext.get("offset"),
                "keep_mask": w_q_param.ext.get("keep_mask"),
                "axes": w_q_param.ext.get("axes")
            }
        )

        minmax_config = MinMaxBlockObserverConfig(axes=self.x_axes)
        self.x_minmax_block_observer = MsMinMaxBlockObserver(minmax_config)

        # 复用 W4A4MXDynamicPerBlockFakeQuantLinear ， 但是这种方法 要求 权重激活的 dual_block_size 必须相同
        # self.inner_x_q_param = QParam(
        #     scheme=QScheme(
        #         dtype=self.x_scheme.dtype,
        #         scope=QScope.PER_BLOCK,
        #         symmetric=self.x_scheme.symmetric,
        #     ),
        #     ext={"axes": self.x_axes},
        # )
        # self.innner_quantlinear = W4A4MXDynamicPerBlockFakeQuantLinear(
        #     x_q_param=self.inner_x_q_param,
        #     w_q_param=self.inner_w_q_param,
        #     w_q=w_q,
        #     bias=bias
        # )

        # self.weight_dual_scale
        self.weight_scale = nn.Parameter(w_q_param.ext.get("scale"), requires_grad=False)
        self.weight_dual_scale = nn.Parameter(w_q_param.ext.get("dual_scale"), requires_grad=False)
        self.weight_offset = nn.Parameter(w_q_param.ext.get("offset"), requires_grad=False)
        self.weight = nn.Parameter(w_q.value, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None

    def __repr__(self) -> str:
        return f"W4A4MXDynamicDualScaleFakeQuantLinear(symmetric={self.w_scheme.symmetric})"

    # def forward(self, x: torch.Tensor) -> torch.Tensor:
    #     w_target_axes = self.w_axes
    #     w_target_axes = [w_target_axes] if isinstance(w_target_axes, int) else w_target_axes
    #     self.w_target_axes = [a + x.ndim if a < 0 else a for a in w_target_axes]

    #     x_target_axes = self.x_axes
    #     x_target_axes = [x_target_axes] if isinstance(x_target_axes, int) else x_target_axes
    #     self.x_target_axes = [a + x.ndim if a < 0 else a for a in x_target_axes]
    #     # act outlier quant - dual-scale
    #     breakpoint()
    #     with with_blocks(x, self.x_target_axes, self.x_dual_block_size) as x_blocks:
    #         dual_scale_axes = [a + 1 for a in self.x_target_axes] if self.x_dual_block_size > 0 else self.x_target_axes
    #         self.x_minmax_block_observer.update(x_blocks, shared_exp_axes=dual_scale_axes)
    #         dual_block_min_val, dual_block_max_val = self.x_minmax_block_observer.get_min_max()
    #         dual_scale_x = FP4_MAX_NORMAL / dual_block_max_val
    #         x_blocks = dual_scale_x * x_blocks.to(torch.float32)
    #     x_dualscaled = x
    #     breakpoint()
    #     # act inner quant-dequant - mxfp
    #     with with_blocks(x_dualscaled, self.x_target_axes, self.x_inner_block_size) as x_blocks:
    #         shared_exp_axes = [a + 1 for a in self.x_target_axes] if self.x_inner_block_size > 0 else self.x_target_axes
    #         self.x_minmax_block_observer.update(x_blocks, shared_exp_axes=shared_exp_axes)
    #         inner_x_min_val, inner_x_max_val = self.x_minmax_block_observer.get_min_max()
    #         x_dualscaled_q_param = calculate_qparam(
    #             inner_x_min_val, inner_x_max_val,
    #             q_dtype=self.x_scheme.dtype,
    #             q_scope=QScope.PER_BLOCK,
    #             symmetric=self.x_scheme.symmetric
    #         )
    #         x_dualscaled_q_dq = fake_quantize(
    #             QStorage(QDType.FLOAT, x_blocks), x_dualscaled_q_param
    #         ).value
    #     breakpoint()

    #     # act outlier de_quant - dual-scale
    #     with with_blocks(x_dualscaled_q_dq, self.x_target_axes, self.x_dual_block_size) as x_blocks:
    #         breakpoint()
    #         x_q_dq = x_blocks.to(torch.float32) / dual_scale_x
    #     breakpoint()

    #     # wei inner de_quant - mxfp
    #     with with_blocks(self.weight, self.w_target_axes, self.w_inner_block_size) as w_blocks:
    #         weight_dualscaled_q_dq = dequantize(
    #             QStorage(QDType.FLOAT, w_blocks), self.inner_w_q_param
    #         ).value
    #     breakpoint()

    #     # wei outlier de_quant - dual_scale
    #     with with_blocks(weight_dualscaled_q_dq, self.w_target_axes, self.w_dual_block_size) as w_blocks:
    #         weight_q_dq = w_blocks.to(torch.float32) / self.weight_dual_scale
    #     breakpoint()

    #     return F.linear(x_q_dq, weight_q_dq, self.bias)



    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # inner_quant_matmul_value = self.innner_quantlinear(x)
        
        w_target_axes = self.w_axes
        w_target_axes = [w_target_axes] if isinstance(w_target_axes, int) else w_target_axes
        self.w_target_axes = [a + self.weight.ndim if a < 0 else a for a in w_target_axes]

        x_target_axes = self.x_axes
        x_target_axes = [x_target_axes] if isinstance(x_target_axes, int) else x_target_axes
        self.x_target_axes = [a + x.ndim if a < 0 else a for a in x_target_axes]

        # act outlier quant - dual-scale
        x, axes_, orig_shape, padded_shape = reshape_to_blocks(x, self.x_target_axes, self.x_dual_block_size)
        dual_scale_axes = [a + 1 for a in axes_] if self.x_dual_block_size > 0 else axes_
        self.x_minmax_block_observer.update(x, shared_exp_axes=dual_scale_axes)
        dual_block_min_val, dual_block_max_val = self.x_minmax_block_observer.get_min_max()
        dual_scale_x = FP4_MAX_NORMAL / dual_block_max_val
        x_dualscaled = dual_scale_x * x.to(torch.float32)
        x_dualscaled = undo_reshape_to_blocks(x_dualscaled, padded_shape, orig_shape, self.x_target_axes)

        # act inner quant-dequant - mxfp
        x_dualscaled, axes_, orig_shape, padded_shape = reshape_to_blocks(x_dualscaled, self.x_target_axes, self.x_inner_block_size)
        shared_exp_axes = [a + 1 for a in axes_] if self.x_inner_block_size > 0 else axes_
        self.x_minmax_block_observer.update(x_dualscaled, shared_exp_axes=shared_exp_axes)
        inner_x_min_val, inner_x_max_val = self.x_minmax_block_observer.get_min_max()
        x_dualscaled_q_param = calculate_qparam(
            inner_x_min_val, inner_x_max_val,
            q_dtype=self.x_scheme.dtype,
            q_scope=QScope.PER_BLOCK,
            symmetric=self.x_scheme.symmetric
        )
        x_dualscaled_q_dq = fake_quantize(QStorage(QDType.FLOAT, x_dualscaled), x_dualscaled_q_param).value
        x_dualscaled_q_dq = undo_reshape_to_blocks(x_dualscaled_q_dq, padded_shape, orig_shape, self.x_target_axes)

        # act outlier de_quant - dual-scale
        x_dualscaled_q_dq, axes_, orig_shape, padded_shape = reshape_to_blocks(x_dualscaled_q_dq, self.x_target_axes, self.x_dual_block_size)
        x_q_dq = x_dualscaled_q_dq.to(torch.float32) / dual_scale_x
        x_q_dq = undo_reshape_to_blocks(x_q_dq, padded_shape, orig_shape, self.x_target_axes)

        # wei inner de_quant - mxfp
        weight_dualscaled = self.weight
        weight_dualscaled, axes_, orig_shape, padded_shape = reshape_to_blocks(weight_dualscaled, self.w_target_axes, self.w_inner_block_size)
        weight_dualscaled_q_dq = dequantize(QStorage(self.w_scheme.dtype, weight_dualscaled), self.inner_w_q_param).value
        weight_dualscaled_q_dq = undo_reshape_to_blocks(weight_dualscaled_q_dq, padded_shape, orig_shape, self.w_target_axes)
        
        # wei outlier de_quant - dual_scale
        weight_dualscaled_q_dq, axes_, orig_shape, padded_shape = reshape_to_blocks(weight_dualscaled_q_dq, self.w_target_axes, self.w_dual_block_size)
        weight_q_dq = weight_dualscaled_q_dq.to(torch.float32) / self.weight_dual_scale
        weight_q_dq = undo_reshape_to_blocks(weight_q_dq, padded_shape, orig_shape, self.w_target_axes)
        
        return F.linear(x_q_dq, weight_q_dq, self.bias)
