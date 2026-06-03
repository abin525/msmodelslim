#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Pytest config for qwen3_5_moe tests. Mocks transformers dependencies when missing.
"""

import sys
import types
from unittest.mock import MagicMock


def _setup_mock_modules():
    if "transformers.masking_utils" not in sys.modules:
        masking_utils = types.ModuleType("transformers.masking_utils")
        masking_utils.create_causal_mask = MagicMock(return_value=None)
        sys.modules["transformers.masking_utils"] = masking_utils

    if "transformers" not in sys.modules:
        try:
            import transformers  # noqa: F401
        except ImportError:
            sys.modules["transformers"] = types.ModuleType("transformers")

    transformers_mod = sys.modules["transformers"]
    setattr(transformers_mod, "masking_utils", sys.modules["transformers.masking_utils"])

    for attr in ("Qwen3_5MoeForConditionalGeneration", "Qwen3_5ForConditionalGeneration", "AutoProcessor"):
        if not hasattr(transformers_mod, attr):
            setattr(transformers_mod, attr, MagicMock(name=attr))


_setup_mock_modules()


def pytest_configure(config):
    _setup_mock_modules()
