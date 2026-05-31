#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Install lightweight stubs for compressed_tensors runtime imports in unit tests."""

from __future__ import annotations

import importlib.machinery
import sys
from types import ModuleType


def _make_module(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=False)
    return module


def install_compressed_tensors_stubs() -> None:
    """Stub minimal compressed_tensors imports required by quant_args."""
    for key in list(sys.modules):
        if key == "compressed_tensors" or key.startswith("compressed_tensors."):
            del sys.modules[key]

    import torch

    class Aliasable:
        @staticmethod
        def get_aliases():
            return {}

    fp8_data = type("FP8Data", (), {"dtype": torch.float16})()

    ct_pkg = _make_module("compressed_tensors")
    ct_pkg.__version__ = "0.9.0.test"
    sys.modules["compressed_tensors"] = ct_pkg

    ct_quant = _make_module("compressed_tensors.quantization")
    sys.modules["compressed_tensors.quantization"] = ct_quant

    ct_quant_args = _make_module("compressed_tensors.quantization.quant_args")
    ct_quant_args.FP8_E4M3_DATA = fp8_data
    sys.modules["compressed_tensors.quantization.quant_args"] = ct_quant_args

    ct_utils = _make_module("compressed_tensors.utils")
    ct_utils.Aliasable = Aliasable
    sys.modules["compressed_tensors.utils"] = ct_utils

    ct_utils_type = _make_module("compressed_tensors.utils.type")
    ct_utils_type.TorchDtype = str
    sys.modules["compressed_tensors.utils.type"] = ct_utils_type
