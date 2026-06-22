#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""MindSpeed patch registration helpers for ParetoQ."""

from msmodelslim.pytorch.qat.paretoq.checkpoint import paretoq_module_load_state_dict_wrapper
from msmodelslim.pytorch.qat.paretoq.config import (
    is_paretoq_qat_enabled,
    resolve_paretoq_quant_params,
    set_paretoq_runtime_config,
    ParetoQRuntimeConfig,
)
from msmodelslim.pytorch.qat.paretoq.parallel_linear import (
    ParetoQColumnParallelLinear,
    ParetoQRowParallelLinear,
    ParetoQSEColumnParallelLinear,
    ParetoQSERowParallelLinear,
)


def register_paretoq_patches(pm, args) -> bool:
    """
    Register ParetoQ patches through MindSpeed patch manager.

    Returns:
        bool: True if paretoq is enabled and patches are registered.
    """
    if not is_paretoq_qat_enabled(args):
        return False

    set_paretoq_runtime_config(
        ParetoQRuntimeConfig(
            qat_scheme=getattr(args, "qat_scheme", "paretoq-w4"),
            qat_paretoq_w_bits=getattr(args, "qat_paretoq_w_bits", 4),
            qat_paretoq_weight_layerwise=getattr(args, "qat_paretoq_weight_layerwise", False),
            qat_paretoq_weight_clip_init=getattr(args, "qat_paretoq_weight_clip_init", "amax"),
        )
    )

    pm.register_patch("megatron.core.tensor_parallel.layers.ColumnParallelLinear", ParetoQColumnParallelLinear)
    pm.register_patch("megatron.core.tensor_parallel.layers.RowParallelLinear", ParetoQRowParallelLinear)
    pm.register_patch("mindspeed_llm.core.transformer.moe.layers.SEColumnParallelLinear", ParetoQSEColumnParallelLinear)
    pm.register_patch("mindspeed_llm.core.transformer.moe.layers.SERowParallelLinear", ParetoQSERowParallelLinear)
    pm.register_patch("torch.nn.Module.load_state_dict", paretoq_module_load_state_dict_wrapper)

    w_bits, _, _ = resolve_paretoq_quant_params()
    if w_bits >= 16:
        import warnings

        warnings.warn(
            "ParetoQ patches registered but effective_w_bits>=16; "
            "weight_clip_val will not be created. Check runtime config / qat-scheme.",
            stacklevel=2,
        )

    return True

