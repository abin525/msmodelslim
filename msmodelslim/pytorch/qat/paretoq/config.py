# Copyright (c) 2025, Huawei Technologies Co., Ltd. All rights reserved.
"""ParetoQ / LSQ QAT argument helpers."""

import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

from msmodelslim.pytorch.qat.paretoq.weight_quant import WEIGHT_CLIP_INIT_AMAX

PARETOQ_DEFAULT_SCHEME = "none"


@dataclass
class ParetoQRuntimeConfig:
    qat_scheme: str = PARETOQ_DEFAULT_SCHEME
    qat_paretoq_w_bits: int = 4
    qat_paretoq_weight_layerwise: bool = False
    qat_paretoq_weight_clip_init: str = WEIGHT_CLIP_INIT_AMAX


_runtime_config: Optional[ParetoQRuntimeConfig] = None


def set_paretoq_runtime_config(config: Optional[ParetoQRuntimeConfig]) -> None:
    global _runtime_config
    _runtime_config = config


def clear_paretoq_runtime_config() -> None:
    set_paretoq_runtime_config(None)


def get_paretoq_runtime_config() -> Optional[ParetoQRuntimeConfig]:
    return _runtime_config


def _runtime_cfg_to_args() -> Optional[SimpleNamespace]:
    if _runtime_config is None:
        return None
    return SimpleNamespace(
        qat_scheme=_runtime_config.qat_scheme,
        qat_paretoq_w_bits=_runtime_config.qat_paretoq_w_bits,
        qat_paretoq_weight_layerwise=_runtime_config.qat_paretoq_weight_layerwise,
        qat_paretoq_weight_clip_init=_runtime_config.qat_paretoq_weight_clip_init,
    )


def paretoq_w_bits_from_args(args) -> int:
    scheme = (getattr(args, "qat_scheme", None) or "").lower()
    if scheme.startswith("paretoq-w"):
        suffix = scheme[len("paretoq-w") :]
        if suffix.isdigit():
            return int(suffix)
    if scheme == "paretoq":
        return int(getattr(args, "qat_paretoq_w_bits", 4))
    return 16


def paretoq_layerwise_from_args(args) -> bool:
    return bool(getattr(args, "qat_paretoq_weight_layerwise", False))


def paretoq_weight_clip_init_from_args(args) -> str:
    return getattr(args, "qat_paretoq_weight_clip_init", WEIGHT_CLIP_INIT_AMAX)


def is_paretoq_qat_enabled(args) -> bool:
    s = (getattr(args, "qat_scheme", None) or "").lower()
    return s == "paretoq" or s.startswith("paretoq-w")


def is_paretoq_qat_active() -> bool:
    """True when ParetoQ is enabled via runtime config or Megatron args."""
    runtime = _runtime_cfg_to_args()
    if runtime is not None and is_paretoq_qat_enabled(runtime):
        return True
    try:
        from megatron.training import get_args

        return is_paretoq_qat_enabled(get_args())
    except Exception:
        return False


def _resolve_args(args=None):
    if args is not None:
        return args

    runtime = _runtime_cfg_to_args()
    if runtime is not None and is_paretoq_qat_enabled(runtime):
        return runtime

    try:
        from megatron.training import get_args

        return get_args()
    except Exception:
        return runtime


def resolve_paretoq_quant_params(args=None):
    resolved = _resolve_args(args)
    if resolved is None:
        return 16, False, WEIGHT_CLIP_INIT_AMAX
    return (
        paretoq_w_bits_from_args(resolved),
        paretoq_layerwise_from_args(resolved),
        paretoq_weight_clip_init_from_args(resolved),
    )


def _format_megatron_style_line(name: str, value, width: int = 34) -> str:
    dots = "." * max(1, width - len(name))
    return f"  {name} {dots} {value}"


def format_paretoq_config(config: ParetoQRuntimeConfig) -> str:
    """Format ParetoQ runtime config for logging."""
    args_ns = SimpleNamespace(
        qat_scheme=config.qat_scheme,
        qat_paretoq_w_bits=config.qat_paretoq_w_bits,
        qat_paretoq_weight_layerwise=config.qat_paretoq_weight_layerwise,
        qat_paretoq_weight_clip_init=config.qat_paretoq_weight_clip_init,
    )
    effective_w_bits = paretoq_w_bits_from_args(args_ns)
    lines = [
        "------------------------ ParetoQ QAT ------------------------",
        _format_megatron_style_line("qat_scheme", config.qat_scheme),
        _format_megatron_style_line("qat_paretoq_w_bits", config.qat_paretoq_w_bits),
        _format_megatron_style_line("effective_w_bits", effective_w_bits),
        _format_megatron_style_line("weight_layerwise", config.qat_paretoq_weight_layerwise),
        _format_megatron_style_line("weight_clip_init", config.qat_paretoq_weight_clip_init),
        "-------------------------------------------------------------",
    ]
    return "\n".join(lines)


def print_paretoq_config(config: ParetoQRuntimeConfig, *, rank0_only: bool = True) -> None:
    """Print ParetoQ config to stdout (visible in training logs)."""
    if rank0_only and os.environ.get("RANK", "0") != "0":
        return
    print(format_paretoq_config(config), flush=True)

