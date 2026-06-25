#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

msmodelslim.core.convert.extend 与 auto_routes 单元测试
"""

import pytest

from msmodelslim.core.convert.auto_routes import resolve_auto_route
from msmodelslim.core.convert.extend import detect_checkpoint_profile, resolve_quant_mode
from msmodelslim.core.convert.types import IRKind
from msmodelslim.utils.exception import UnsupportedError


class TestResolveAutoRoute:
    """测试 resolve_auto_route（经 extend 注册表）"""

    def test_resolve_auto_route_return_fp8_to_float_when_src_fp8_dst_float(self):
        route = resolve_auto_route(IRKind.FP8_BLOCK, IRKind.FLOAT)
        assert route == [IRKind.FP8_BLOCK, IRKind.FLOAT]

    def test_resolve_auto_route_return_fp8_to_mxfp8_via_float_when_src_fp8_dst_mxfp8(self):
        route = resolve_auto_route(IRKind.FP8_BLOCK, IRKind.W8A8_MXFP8)
        assert route == [IRKind.FP8_BLOCK, IRKind.FLOAT, IRKind.W8A8_MXFP8]

    def test_resolve_auto_route_return_float_to_mxfp8_when_src_float_dst_mxfp8(self):
        route = resolve_auto_route(IRKind.FLOAT, IRKind.W8A8_MXFP8)
        assert route == [IRKind.FLOAT, IRKind.W8A8_MXFP8]

    def test_resolve_auto_route_return_gptq_to_float(self):
        route = resolve_auto_route(IRKind.GPTQ_INT4, IRKind.FLOAT)
        assert route == [IRKind.GPTQ_INT4, IRKind.FLOAT]

    def test_resolve_auto_route_raise_error_when_pair_not_registered(self):
        with pytest.raises(UnsupportedError, match="No auto route"):
            resolve_auto_route(IRKind.INT4_PACKED, IRKind.W8A8_MXFP8)


class TestDetectCheckpointProfile:
    """测试 checkpoint 级 profile 识别"""

    def test_detect_checkpoint_profile_fp8(self):
        cfg = {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}}
        profile = detect_checkpoint_profile(cfg)
        assert profile.layout == "fp8_block"
        assert profile.quant_method == "fp8"

    def test_detect_checkpoint_profile_float_when_no_qcfg(self):
        profile = detect_checkpoint_profile({"torch_dtype": "bfloat16"})
        assert profile.layout == "float"
        assert profile.quant_method is None

    def test_detect_checkpoint_profile_raise_on_invalid_fp8_fmt(self):
        cfg = {"quantization_config": {"quant_method": "fp8", "fmt": "e5m2"}}
        with pytest.raises(ValueError, match="unsupported fp8 fmt"):
            detect_checkpoint_profile(cfg)


class TestResolveQuantMode:
    """测试 resolve_quant_mode"""

    def test_resolve_quant_mode_return_fp8_mode(self):
        mode = resolve_quant_mode({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}})
        assert mode.name == "fp8_block"

    def test_resolve_quant_mode_return_gptq_mode(self):
        mode = resolve_quant_mode({"quantization_config": {"quant_method": "gptq", "bits": 4, "sym": True}})
        assert mode.name == "gptq"

    def test_resolve_quant_mode_return_float_mode(self):
        mode = resolve_quant_mode({})
        assert mode.name == "float"
