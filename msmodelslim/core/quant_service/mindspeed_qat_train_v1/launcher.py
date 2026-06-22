#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Torchrun worker launcher for MindSpeed QAT training.

Responsibilities:
1) Parse posttrain arguments.
2) Inject ParetoQ runtime patches before importing/executing training entry.
3) Execute original training script as __main__.
"""

import argparse
import os
import runpy
import sys
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import List

from msmodelslim.pytorch.qat.paretoq.config import (
    get_paretoq_runtime_config,
    is_paretoq_qat_enabled,
    print_paretoq_config,
)


def _ensure_mindspeed_npu_runtime() -> None:
    """Load MindSpeed NPU adaptor before Megatron fusion modules are imported."""
    import mindspeed_llm  # noqa: F401


def _disable_megatron_torch_compile() -> None:
    """Avoid torch inductor failures during Megatron JIT warmup on multi-NPU hosts."""
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    with suppress(Exception):
        import torch._dynamo

        torch._dynamo.config.disable = True
    with suppress(Exception):
        import megatron.core.jit as megatron_jit

        if getattr(megatron_jit.jit_fuser, "__name__", "") == "compile":
            megatron_jit.jit_fuser = lambda fn: fn


def _strip_remainder_leading_sentinel(args: List[str]) -> List[str]:
    if args and args[0] == "--":
        return args[1:]
    return args


_ARG_QAT_SCHEME = "--qat-scheme"
_ARG_QAT_PARETOQ_W_BITS = "--qat-paretoq-w-bits"
_ARG_QAT_PARETOQ_WEIGHT_CLIP_INIT = "--qat-paretoq-weight-clip-init"
_ARG_QAT_PARETOQ_WEIGHT_LAYERWISE = "--qat-paretoq-weight-layerwise"
_PARETOQ_ONLY_FLAGS = {_ARG_QAT_PARETOQ_WEIGHT_LAYERWISE}
_PARETOQ_VALUE_ARGS = {
    _ARG_QAT_PARETOQ_W_BITS,
    _ARG_QAT_PARETOQ_WEIGHT_CLIP_INIT,
}


def _extract_paretoq_args(argv: List[str]) -> SimpleNamespace:
    scheme = "none"
    w_bits = 4
    layerwise = False
    clip_init = "amax"

    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token == _ARG_QAT_SCHEME and idx + 1 < len(argv):
            scheme = argv[idx + 1]
            idx += 2
            continue
        if token == _ARG_QAT_PARETOQ_W_BITS and idx + 1 < len(argv):
            try:
                w_bits = int(argv[idx + 1])
            except ValueError:
                pass
            idx += 2
            continue
        if token == _ARG_QAT_PARETOQ_WEIGHT_CLIP_INIT and idx + 1 < len(argv):
            clip_init = argv[idx + 1]
            idx += 2
            continue
        if token == _ARG_QAT_PARETOQ_WEIGHT_LAYERWISE:
            layerwise = True
            idx += 1
            continue
        idx += 1

    return SimpleNamespace(
        qat_scheme=scheme,
        qat_paretoq_w_bits=w_bits,
        qat_paretoq_weight_layerwise=layerwise,
        qat_paretoq_weight_clip_init=clip_init,
    )


def _strip_paretoq_cli_args(argv: List[str]) -> List[str]:
    """Remove ParetoQ-only flags before posttrain argparse (patches already applied)."""
    stripped: List[str] = []
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token == _ARG_QAT_SCHEME and idx + 1 < len(argv):
            scheme = argv[idx + 1]
            if is_paretoq_qat_enabled(SimpleNamespace(qat_scheme=scheme)):
                idx += 2
                continue
            stripped.extend([token, argv[idx + 1]])
            idx += 2
            continue
        if token in _PARETOQ_VALUE_ARGS and idx + 1 < len(argv):
            idx += 2
            continue
        if token in _PARETOQ_ONLY_FLAGS:
            idx += 1
            continue
        stripped.append(token)
        idx += 1
    return stripped


def _inject_paretoq_patches(posttrain_args: List[str]) -> None:
    args_ns = _extract_paretoq_args(posttrain_args)
    if getattr(args_ns, "qat_scheme", "none") in ("none", "", None):
        return

    try:
        from mindspeed.patch_utils import MindSpeedPatchesManager
        from msmodelslim.pytorch.mindspeed_adapter.paretoq_feature import register_paretoq_patches

        register_paretoq_patches(MindSpeedPatchesManager, args_ns)
        MindSpeedPatchesManager.apply_patches()
    except Exception as exc:
        raise RuntimeError(f"Failed to inject ParetoQ patches before training launch: {exc}") from exc


def main():
    _ensure_mindspeed_npu_runtime()
    _disable_megatron_torch_compile()

    parser = argparse.ArgumentParser(description="Launch MindSpeed training with ParetoQ patch injection.")
    parser.add_argument("--posttrain-script", required=True, type=str, help="Path to posttrain training script")
    parser.add_argument("posttrain_args", nargs=argparse.REMAINDER, help="Arguments for posttrain script")
    args = parser.parse_args()

    posttrain_args = _strip_remainder_leading_sentinel(args.posttrain_args)
    _inject_paretoq_patches(posttrain_args)
    paretoq_args = _extract_paretoq_args(posttrain_args)
    if is_paretoq_qat_enabled(paretoq_args):
        cfg = get_paretoq_runtime_config()
        if cfg is not None:
            print_paretoq_config(cfg)
    posttrain_args = _strip_paretoq_cli_args(posttrain_args)

    script = Path(args.posttrain_script)
    if not script.exists():
        raise FileNotFoundError(f"Training script not found: {script}")

    sys.argv = [str(script)] + posttrain_args
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
