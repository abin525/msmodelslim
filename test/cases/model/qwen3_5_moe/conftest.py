#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/Mulan PSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import sys
import types
import importlib.util
from unittest.mock import MagicMock


def _setup_mock_modules():
    _created = {}

    if "scipy" not in sys.modules:
        scipy = types.ModuleType("scipy")
        scipy.__spec__ = importlib.util.spec_from_loader("scipy", loader=None)
        scipy.__path__ = []
        linalg = types.ModuleType("scipy.linalg")
        linalg.__spec__ = importlib.util.spec_from_loader("scipy.linalg", loader=None)
        linalg.qr = MagicMock()
        optimize = types.ModuleType("scipy.optimize")
        optimize.__spec__ = importlib.util.spec_from_loader("scipy.optimize", loader=None)
        optimize.linear_sum_assignment = MagicMock()
        scipy.linalg = linalg
        scipy.optimize = optimize
        sys.modules["scipy"] = scipy
        sys.modules["scipy.linalg"] = linalg
        sys.modules["scipy.optimize"] = optimize
        _created.update({"scipy": scipy, "scipy.linalg": linalg, "scipy.optimize": optimize})

    if "transformers.models.qwen3_5" not in sys.modules:
        qwen3_5 = types.ModuleType("transformers.models.qwen3_5")
        qwen3_5.__spec__ = importlib.util.spec_from_loader("transformers.models.qwen3_5", loader=None)
        qwen3_5.__path__ = []
        modeling = types.ModuleType("transformers.models.qwen3_5.modeling_qwen3_5")
        modeling.__spec__ = importlib.util.spec_from_loader("transformers.models.qwen3_5.modeling_qwen3_5", loader=None)
        modeling.Qwen3_5Attention = MagicMock()
        modeling.Qwen3_5MLP = MagicMock()
        modeling.Qwen3_5RMSNorm = MagicMock()
        modeling.Qwen3_5TextRotaryEmbedding = MagicMock()
        qwen3_5.modeling_qwen3_5 = modeling
        sys.modules["transformers.models.qwen3_5"] = qwen3_5
        sys.modules["transformers.models.qwen3_5.modeling_qwen3_5"] = modeling
        models = sys.modules.get("transformers.models")
        if models is not None and not hasattr(models, "qwen3_5"):
            setattr(models, "qwen3_5", qwen3_5)
        _created.update(
            {
                "transformers.models.qwen3_5": qwen3_5,
                "transformers.models.qwen3_5.modeling_qwen3_5": modeling,
            }
        )

    return _created


_created_modules = _setup_mock_modules()


def pytest_unconfigure(config):
    for name in _created_modules:
        sys.modules.pop(name, None)
