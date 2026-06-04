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

import pytest
import torch
from torch import nn
from pydantic import ValidationError

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantizer.linear import LinearQConfig, LinearQuantizer
from msmodelslim.utils.exception import SchemaValidateError


class TestLinearQConfig:
    """测试LinearQConfig配置类"""

    @staticmethod
    def test_linear_qconfig_stores_act_and_weight_when_mxfp8_mxfp4_given():
        """场景：传入 mxfp8 act / mxfp4 weight 配置。预期：字段保存正确。"""
        act_config = QConfig(dtype="mxfp8", scope="per_block", method="minmax", symmetric=True)
        weight_config = QConfig(dtype="mxfp4", scope="per_block", method="minmax", symmetric=True)

        config = LinearQConfig(act=act_config, weight=weight_config)

        assert config.act == act_config
        assert config.weight == weight_config

    @staticmethod
    def test_linear_qconfig_raises_schema_error_when_fields_missing():
        """场景：缺少必需字段。预期：SchemaValidateError。"""
        with pytest.raises(SchemaValidateError):  # 具体异常类型取决于pydantic配置
            LinearQConfig()


class TestLinearQuantizer:  # pylint: disable=attribute-defined-outside-init
    """测试Linear量化器"""

    @pytest.fixture(autouse=True)
    def _setup_linear_configs(self):
        self.act_config = QConfig(
            dtype="mxfp8",
            scope="per_block",
            method="minmax",
            symmetric=True,
        )
        self.weight_config = QConfig(
            dtype="mxfp4",
            scope="per_block",
            method="minmax",
            symmetric=True,
        )
        self.config = LinearQConfig(act=self.act_config, weight=self.weight_config)

    @staticmethod
    def test_deploy_returns_module_when_mxfp8_mxfp4_setup_done():
        """场景：mxfp8/mxfp4 配置 setup 后 deploy。预期：返回非 None 模块。"""
        act_config = QConfig(dtype="mxfp8", scope="per_block", method="minmax", symmetric=True)
        weight_config = QConfig(dtype="mxfp4", scope="per_block", method="minmax", symmetric=True)

        config = LinearQConfig(act=act_config, weight=weight_config)
        quantizer = LinearQuantizer(config)
        linear = nn.Linear(10, 10)
        quantizer.setup(linear)
        deployed_quantizer = quantizer.deploy()
        assert deployed_quantizer is not None

    def test_linear_quantizer_instantiates_when_valid_config_given(self):
        """场景：有效 mxfp8/mxfp4 配置。预期：实例化成功。"""
        quantizer = LinearQuantizer(self.config)
        assert quantizer is not None

    def test_setup_succeeds_when_valid_linear_module_given(self):
        """场景：传入合法 Linear 模块。预期：setup 不抛异常。"""
        quantizer = LinearQuantizer(self.config)
        quantizer.setup(nn.Linear(10, 20))

    def test_setup_raises_validation_error_when_module_none(self):
        """场景：setup 传入 None。预期：ValidationError。"""
        quantizer = LinearQuantizer(self.config)
        with pytest.raises(ValidationError):
            quantizer.setup(None)

    def test_get_q_storage_populated_when_mxfp8_mxfp4_setup_done(self):
        """场景：mxfp8/mxfp4 setup 后查询量化参数。预期：q_param/q_storage 非 None。"""
        quantizer = LinearQuantizer(self.config)
        linear = nn.Linear(10, 20)
        quantizer.setup(linear)
        assert quantizer.weight_quantizer.get_q_param() is not None
        assert quantizer.weight_quantizer.get_q_storage() is not None

    def test_forward_raises_attribute_error_when_not_setup(self):
        """场景：未 setup 直接 forward。预期：weight quantizer 未初始化。"""
        quantizer = LinearQuantizer(self.config)
        with pytest.raises(AttributeError, match="weight"):
            quantizer(torch.randn(10, 10))
