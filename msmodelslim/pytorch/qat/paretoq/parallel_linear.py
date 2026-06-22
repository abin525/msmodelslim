# Copyright (c) 2025, Huawei Technologies Co., Ltd. All rights reserved.
# pylint: disable=unnecessary-dunder-call,attribute-defined-outside-init
"""Megatron tensor-parallel linear layers with ParetoQ weight fake-quant."""

from typing import Optional

import torch

from megatron.core.tensor_parallel.layers import (
    ColumnParallelLinear as _MegatronColumnParallelLinear,
    RowParallelLinear as _MegatronRowParallelLinear,
    linear_with_frozen_weight,
    linear_with_grad_accumulation_and_async_allreduce,
)
from megatron.core.tensor_parallel.mappings import (
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
    scatter_to_tensor_model_parallel_region,
)

from mindspeed.core.transformer.moe.layers import (
    linear_with_grad_accumulation_and_async_allreduce as moe_linear_with_grad,
    linear_with_frozen_weight as moe_linear_with_frozen,
)
from mindspeed_llm.core.transformer.moe.layers import SEColumnParallelLinear, SERowParallelLinear

from msmodelslim.pytorch.qat.paretoq.config import resolve_paretoq_quant_params
from msmodelslim.pytorch.qat.paretoq.weight_quant import fake_quant_weight, init_weight_clip_from_weight

import megatron.core.tensor_parallel.layers as _tp_layers


def _call_megatron_column_parallel_init(instance, *args, **kwargs):
    """Call Megatron column init while module patch names still resolve correctly."""
    patched_row = _tp_layers.RowParallelLinear
    patched_col = _tp_layers.ColumnParallelLinear
    try:
        _tp_layers.RowParallelLinear = _MegatronRowParallelLinear
        _tp_layers.ColumnParallelLinear = _MegatronColumnParallelLinear
        _MegatronColumnParallelLinear.__init__(instance, *args, **kwargs)
    finally:
        _tp_layers.RowParallelLinear = patched_row
        _tp_layers.ColumnParallelLinear = patched_col


def _call_megatron_row_parallel_init(instance, *args, **kwargs):
    """Call Megatron row init while module patch names still resolve correctly."""
    patched_row = _tp_layers.RowParallelLinear
    patched_col = _tp_layers.ColumnParallelLinear
    try:
        _tp_layers.RowParallelLinear = _MegatronRowParallelLinear
        _tp_layers.ColumnParallelLinear = _MegatronColumnParallelLinear
        _MegatronRowParallelLinear.__init__(instance, *args, **kwargs)
    finally:
        _tp_layers.RowParallelLinear = patched_row
        _tp_layers.ColumnParallelLinear = patched_col


class ParetoQColumnParallelLinear(_MegatronColumnParallelLinear):
    """Column-parallel linear with optional ParetoQ weight fake-quant."""

    def __init__(self, *args, **kwargs):
        _call_megatron_column_parallel_init(self, *args, **kwargs)
        self._paretoq_w_bits, self._paretoq_layerwise, self._paretoq_clip_init = resolve_paretoq_quant_params()
        if self.weight is not None and self._paretoq_w_bits < 16:
            self.weight_clip_val = torch.nn.Parameter(
                init_weight_clip_from_weight(self.weight, self._paretoq_w_bits, self._paretoq_clip_init).to(
                    device=self.weight.device, dtype=self.weight.dtype
                )
            )

    def forward(
        self,
        input_: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
    ):
        if weight is None:
            weight = self.weight
        if weight is not None and hasattr(self, "weight_clip_val") and self._paretoq_w_bits < 16:
            weight = fake_quant_weight(weight, self.weight_clip_val, self._paretoq_w_bits, self._paretoq_layerwise).to(
                weight.dtype
            )
        return super().forward(input_, weight, runtime_gather_output)


class ParetoQRowParallelLinear(_MegatronRowParallelLinear):
    """Row-parallel linear with optional ParetoQ weight fake-quant."""

    def __init__(self, *args, **kwargs):
        _call_megatron_row_parallel_init(self, *args, **kwargs)
        self._paretoq_w_bits, self._paretoq_layerwise, self._paretoq_clip_init = resolve_paretoq_quant_params()
        if self.weight is not None and self._paretoq_w_bits < 16:
            self.weight_clip_val = torch.nn.Parameter(
                init_weight_clip_from_weight(self.weight, self._paretoq_w_bits, self._paretoq_clip_init).to(
                    device=self.weight.device, dtype=self.weight.dtype
                )
            )

    def forward(self, input_):
        if self.config._cpu_offloading_context is not None:
            if self.config._cpu_offloading_context.inside_context is True:
                assert self.config.cpu_offloading is False, (  # nosec B101
                    "CPU Offloading cannot be enabled while using non-TE modules"
                )

        weight = self.weight
        if hasattr(self, "weight_clip_val") and self._paretoq_w_bits < 16:
            weight = fake_quant_weight(
                self.weight, self.weight_clip_val, self._paretoq_w_bits, self._paretoq_layerwise
            ).to(self.weight.dtype)

        if self.input_is_parallel:
            input_parallel = input_
        else:
            assert not self.sequence_parallel  # nosec B101
            input_parallel = scatter_to_tensor_model_parallel_region(input_)

        if not weight.requires_grad:
            self._forward_impl = linear_with_frozen_weight
        else:
            self._forward_impl = linear_with_grad_accumulation_and_async_allreduce

        output_parallel = self._forward_impl(
            input=input_parallel,
            weight=weight,
            bias=None,
            gradient_accumulation_fusion=self.gradient_accumulation_fusion,
            allreduce_dgrad=False,
            sequence_parallel=False,
            grad_output_buffer=None,
        )

        if self.explicit_expert_comm:
            assert self.skip_bias_add  # nosec B101
            output_ = output_parallel
        elif self.sequence_parallel:
            output_ = reduce_scatter_to_sequence_parallel_region(output_parallel)
        else:
            output_ = reduce_from_tensor_model_parallel_region(output_parallel)
        if not self.skip_bias_add:
            output = (output_ + self.bias) if self.bias is not None else output_
            output_bias = None
        else:
            output = output_
            output_bias = self.bias
        return output, output_bias


class ParetoQSEColumnParallelLinear(SEColumnParallelLinear):
    """MoE overlap path: column-parallel + ParetoQ (delegates to SE forward after quant)."""

    def __init__(self, *args, **kwargs):
        shared_expert = kwargs.pop("shared_expert", False)
        _call_megatron_column_parallel_init(self, *args, **kwargs)
        self.shared_expert = shared_expert
        self._paretoq_w_bits, self._paretoq_layerwise, self._paretoq_clip_init = resolve_paretoq_quant_params()
        if self.weight is not None and self._paretoq_w_bits < 16:
            self.weight_clip_val = torch.nn.Parameter(
                init_weight_clip_from_weight(self.weight, self._paretoq_w_bits, self._paretoq_clip_init).to(
                    device=self.weight.device, dtype=self.weight.dtype
                )
            )

    def forward(self, input_: torch.Tensor, weight: Optional[torch.Tensor] = None):
        if weight is None:
            weight = self.weight
        if weight is not None and hasattr(self, "weight_clip_val") and self._paretoq_w_bits < 16:
            weight = fake_quant_weight(weight, self.weight_clip_val, self._paretoq_w_bits, self._paretoq_layerwise).to(
                weight.dtype
            )
        return super().forward(input_, weight)


class ParetoQSERowParallelLinear(SERowParallelLinear):
    """MoE overlap path: row-parallel + ParetoQ."""

    def __init__(self, *args, **kwargs):
        shared_expert = kwargs.pop("shared_expert", False)
        _call_megatron_row_parallel_init(self, *args, **kwargs)
        self.shared_expert = shared_expert
        self._paretoq_w_bits, self._paretoq_layerwise, self._paretoq_clip_init = resolve_paretoq_quant_params()
        if self.weight is not None and self._paretoq_w_bits < 16:
            self.weight_clip_val = torch.nn.Parameter(
                init_weight_clip_from_weight(self.weight, self._paretoq_w_bits, self._paretoq_clip_init).to(
                    device=self.weight.device, dtype=self.weight.dtype
                )
            )

    def forward(self, input_):
        if self.config._cpu_offloading_context is not None:
            if self.config._cpu_offloading_context.inside_context is True and self.config.cpu_offloading:
                raise ValueError("CPU Offloading cannot be enabled while using non-TE modules")

        weight = self.weight
        if hasattr(self, "weight_clip_val") and self._paretoq_w_bits < 16:
            weight = fake_quant_weight(
                self.weight, self.weight_clip_val, self._paretoq_w_bits, self._paretoq_layerwise
            ).to(self.weight.dtype)

        if self.input_is_parallel:
            input_parallel = input_
        else:
            if self.sequence_parallel:
                raise ValueError("Sequence parallel should not be enabled when scattering input")
            input_parallel = scatter_to_tensor_model_parallel_region(input_)

        if not weight.requires_grad:
            self._forward_impl = moe_linear_with_frozen
        else:
            self._forward_impl = moe_linear_with_grad
        output_parallel = self._forward_impl(
            input=input_parallel,
            weight=weight,
            bias=None,
            gradient_accumulation_fusion=self.gradient_accumulation_fusion,
            async_grad_allreduce=False,
            sequence_parallel=False,
        )

        if self.explicit_expert_comm or self.shared_expert:
            if not self.skip_bias_add:
                raise ValueError("skip_bias_add must be enabled when using explicit_expert_comm or shared_expert")
            output_ = output_parallel
        elif self.sequence_parallel:
            output_ = reduce_scatter_to_sequence_parallel_region(output_parallel)
        else:
            output_ = reduce_from_tensor_model_parallel_region(output_parallel)
        if not self.skip_bias_add:
            output = (output_ + self.bias) if self.bias is not None else output_
            output_bias = None
        else:
            output = output_
            output_bias = self.bias
        return output, output_bias
