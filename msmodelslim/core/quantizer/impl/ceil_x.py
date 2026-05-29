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
from pydantic import validate_call

import msmodelslim.ir as qir
from msmodelslim.ir.api import calculate_qparam, quantize, dequantize
from msmodelslim.ir.qal import QABCRegistry, QStorage, QParam, QScheme, QScope, QDType
from msmodelslim.core.observer import MsMinMaxBlockObserver, MinMaxBlockObserverConfig
from msmodelslim.utils.exception import SpecError, SchemaValidateError
from msmodelslim.utils.logging import logger_setter
from msmodelslim.ir.utils import reshape_to_blocks, undo_reshape_to_blocks
from ..base import AutoWeightQuantizer, AutoActQuantizer, QConfig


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

        self.axes = config.ext.get("axes", -1)
        if not isinstance(self.axes, (int, list)):
            raise SchemaValidateError(f"Invalid value for 'axes': {self.axes}. Expected int or list[int].")
        self.block_size = config.dtype.mx_finfo.block_size

        # ceil_x value: max_val is rounded up to the nearest multiple of this value
        self.ceil_x_value = config.ext.get("ceil_x_value", 6.0)

        self.w_q_param: Optional[QParam] = None
        self.w_q_storage: Optional[QStorage] = None
        self._orig_shape = None
        self._padded_shape = None

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.w_q_storage is None:
            raise SpecError("No weight was set", action="please call init_weight first")

        dequant_value = dequantize(self.w_q_storage, self.w_q_param).value
        dequant_value = undo_reshape_to_blocks(dequant_value, self._padded_shape, self._orig_shape, self.axes)
        return dequant_value

    @validate_call(config=dict(arbitrary_types_allowed=True))
    def init_weight(self, weight: QStorage, bias: Optional[torch.Tensor] = None) -> None:
        minmax_config = MinMaxBlockObserverConfig(axes=self.axes)
        minmax_block_observer = MsMinMaxBlockObserver(minmax_config)
        weight_value = weight.value.detach()
        axes = self.axes
        axes = [axes] if isinstance(axes, int) else axes
        axes = [x + weight_value.ndim if x < 0 else x for x in axes]

        weight_value, axes_, orig_shape, padded_shape = reshape_to_blocks(weight_value, axes, self.block_size)
        shared_exp_axes = [x + 1 for x in axes_] if self.block_size > 0 else axes_
        self._orig_shape = orig_shape
        self._padded_shape = padded_shape

        minmax_block_observer.update(weight_value, sync=self.sync, shared_exp_axes=shared_exp_axes)

        min_val, max_val = minmax_block_observer.get_min_max()

        # ceil_x: round max_val up to the nearest multiple of ceil_x_value
        max_val = torch.ceil(max_val / self.ceil_x_value) * self.ceil_x_value

        self.w_q_param = calculate_qparam(
            min_val=min_val,
            max_val=max_val,
            q_dtype=QDType(self.config.dtype),
            q_scope=QScope(self.config.scope),
            symmetric=self.config.symmetric,
            axes=self.config.ext.get("axes"),
        )
        self.w_q_param.ext["axes"] = self.axes
        self.w_q_storage = quantize(QStorage(QDType.FLOAT, weight_value), self.w_q_param)
        dequant_value = dequantize(self.w_q_storage, self.w_q_param).value
        dequant_value = undo_reshape_to_blocks(dequant_value, self._padded_shape, self._orig_shape, axes)
        self.w_q_storage.value = undo_reshape_to_blocks(
            self.w_q_storage.value, self._padded_shape, self._orig_shape, axes
        )

    def get_q_storage(self) -> QStorage:
        return self.w_q_storage

    def get_q_param(self) -> QParam:
        return self.w_q_param


@QABCRegistry.multi_register(
    dispatch_key=[
        (qir.mxfp4_per_block_sym, "ceil_x"),
    ],
    abc_type=AutoActQuantizer,
)
class MXActPerBlockCeilX(AutoActQuantizer):
    def __init__(self, config: QConfig):
        super().__init__()
        self.config = config
        self.axes = config.ext.get("axes", -1)
        if not isinstance(self.axes, (int, list)):
            raise SchemaValidateError(f"Invalid value for 'axes': {self.axes}. Expected int or list[int].")
        self.q_param = QParam(
            scheme=QScheme(
                dtype=config.dtype,
                scope=config.scope,
                symmetric=config.symmetric,
            ),
            ext={"axes": self.axes},
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def get_q_param(self) -> QParam:
        if self.q_param is None:
            return QParam(scheme=self.config.to_scheme())
        return self.q_param

    def is_data_free(self) -> bool:
        return True
