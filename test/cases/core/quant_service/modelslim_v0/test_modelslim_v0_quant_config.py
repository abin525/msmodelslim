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

"""
Unit tests for `modelslim_v0.quant_config`.

These tests focus on:
- Conversion from base quant config to the concrete v0 config.
- Verification of dump_quant_config field propagation.
"""

from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest

from msmodelslim.core.quant_service.modelslim_v0.quant_config import (
    ModelslimV0QuantConfig,
    QuantSpec,
    load_specific_config,
)
from msmodelslim.core.quant_service.interface import BaseQuantConfig


def test_modelslim_v0_quant_config_from_base():
    """验证 `from_base` 能够正确地从 BaseQuantConfig 构造具体配置。"""
    base_cfg = Mock(spec=BaseQuantConfig)
    base_cfg.apiversion = "v0"
    base_cfg.spec = {
        "calib_dataset": "test_dataset",
    }

    quant_cfg = ModelslimV0QuantConfig.from_base(base_cfg)

    assert isinstance(quant_cfg, ModelslimV0QuantConfig)
    assert quant_cfg.apiversion == "v0"
    assert isinstance(quant_cfg.spec, QuantSpec)
    assert quant_cfg.spec.calib_dataset == "test_dataset"


def test_modelslim_v0_quant_config_from_base_with_dump_flag_true():
    """验证 `from_base` 能够正确传递 dump_quant_config=True。"""
    base_cfg = Mock(spec=BaseQuantConfig)
    base_cfg.apiversion = "v0"
    base_cfg.dump_quant_config = True
    base_cfg.spec = {
        "calib_dataset": "test_dataset",
    }

    quant_cfg = ModelslimV0QuantConfig.from_base(base_cfg)

    assert quant_cfg.dump_quant_config is True


def test_modelslim_v0_quant_config_from_base_with_dump_flag_false():
    """验证 `from_base` 在未设置 dump_quant_config 时使用默认值 False。"""
    base_cfg = Mock(spec=BaseQuantConfig)
    base_cfg.apiversion = "v0"
    base_cfg.spec = {
        "calib_dataset": "test_dataset",
    }

    quant_cfg = ModelslimV0QuantConfig.from_base(base_cfg)

    assert quant_cfg.dump_quant_config is False


def test_load_specific_config_with_dict_spec():
    """验证 `load_specific_config` 能够从 dict 规范正常生成配置。"""
    yaml_spec = {
        "calib_dataset": "test_dataset",
        "batch_size": 8,
    }

    cfg = load_specific_config(yaml_spec)

    assert isinstance(cfg, QuantSpec)
    assert cfg.calib_dataset == "test_dataset"
    assert cfg.batch_size == 8


def test_load_specific_config_with_quant_spec():
    """验证 `load_specific_config` 对已经是 QuantSpec 的对象直接返回。"""
    spec = QuantSpec(calib_dataset="existing", batch_size=16)

    cfg = load_specific_config(spec)

    assert cfg is spec
