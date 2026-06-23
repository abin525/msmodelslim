# Copyright (c) 2025, Huawei Technologies Co., Ltd. All rights reserved.
"""ParetoQ / LSQ weight QAT primitives."""

import importlib.util


def _megatron_tp_layers_available() -> bool:
    try:
        return importlib.util.find_spec("megatron.core.tensor_parallel.layers") is not None
    except (ModuleNotFoundError, AttributeError, ValueError):
        return False

from msmodelslim.pytorch.qat.paretoq.checkpoint import (
    init_missing_paretoq_weight_clip_vals,
    paretoq_module_load_state_dict_wrapper,
)
from msmodelslim.pytorch.qat.paretoq.config import (
    ParetoQRuntimeConfig,
    clear_paretoq_runtime_config,
    get_paretoq_runtime_config,
    is_paretoq_qat_active,
    is_paretoq_qat_enabled,
    paretoq_layerwise_from_args,
    paretoq_w_bits_from_args,
    paretoq_weight_clip_init_from_args,
    resolve_paretoq_quant_params,
    set_paretoq_runtime_config,
)
from msmodelslim.pytorch.qat.paretoq.linear import QuantizeLinear
from msmodelslim.pytorch.qat.paretoq.ops import LsqBinaryTernaryExtension, StretchedElasticQuant
from msmodelslim.pytorch.qat.paretoq.weight_quant import (
    WEIGHT_CLIP_INIT_AMAX,
    WEIGHT_CLIP_INIT_CHOICES,
    WEIGHT_CLIP_INIT_MEAN2_SQRT_QP,
    fake_quant_weight,
    init_weight_clip_from_weight,
)

__all__ = [
    "LsqBinaryTernaryExtension",
    "StretchedElasticQuant",
    "QuantizeLinear",
    "fake_quant_weight",
    "init_missing_paretoq_weight_clip_vals",
    "init_weight_clip_from_weight",
    "paretoq_module_load_state_dict_wrapper",
    "paretoq_w_bits_from_args",
    "paretoq_layerwise_from_args",
    "paretoq_weight_clip_init_from_args",
    "resolve_paretoq_quant_params",
    "WEIGHT_CLIP_INIT_AMAX",
    "WEIGHT_CLIP_INIT_MEAN2_SQRT_QP",
    "WEIGHT_CLIP_INIT_CHOICES",
    "is_paretoq_qat_active",
    "is_paretoq_qat_enabled",
    "ParetoQRuntimeConfig",
    "set_paretoq_runtime_config",
    "get_paretoq_runtime_config",
    "clear_paretoq_runtime_config",
]

if _megatron_tp_layers_available():
    from msmodelslim.pytorch.qat.paretoq.parallel_linear import (  # noqa: F401
        ParetoQColumnParallelLinear,
        ParetoQRowParallelLinear,
        ParetoQSEColumnParallelLinear,
        ParetoQSERowParallelLinear,
    )

    __all__.extend(
        [
            "ParetoQColumnParallelLinear",
            "ParetoQRowParallelLinear",
            "ParetoQSEColumnParallelLinear",
            "ParetoQSERowParallelLinear",
        ]
    )
