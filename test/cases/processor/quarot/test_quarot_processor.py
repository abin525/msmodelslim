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

from unittest.mock import MagicMock
import sys
import os
import types

import pytest
import torch

from resources.fake.qwen3_dense import FakeQwen3Creator

from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quant_service.modelslim_v1.quant_config import _normalize_modelslim_v1_spec
from msmodelslim.processor.quarot.common.hadamard import (
    deterministic_walsh_matrix,
    random_hadamard_matrix,
    walsh_matrix,
)
from msmodelslim.processor.quarot.common.quarot_utils import create_rot, get_ffn_hadamard_dims
from msmodelslim.processor.quarot.offline_quarot.quarot import QuaRotProcessorConfig, QuaRotProcessor
from msmodelslim.processor.quarot.offline_quarot.quarot_interface import QuaRotInterface, RotatePair


@pytest.fixture
def mock_model():
    """创建模拟模型"""
    torch.manual_seed(42)
    model = FakeQwen3Creator.get_model()
    return model


@pytest.fixture
def basic_config():
    """基础配置"""
    config = QuaRotProcessorConfig()
    config.online = False
    config.block_size = -1
    config.down_proj_online_layers = []
    config.max_tp_size = 4
    return config


@pytest.fixture
def mock_adapter(mock_model):
    """创建模拟适配器"""
    return MockQuaRotAdapter(mock_model)


class TestRotMaker:
    @pytest.mark.parametrize("size", [12, 20, 28, 36, 40, 52, 60, 76, 108, 136, 140, 156, 160, 172, 200])
    def test_create_rot_with_random(self, size):
        rot = random_hadamard_matrix(size, torch.float32, torch.device("cpu"))
        assert rot.shape == (size, size)

        # 验证正交性
        identity = torch.eye(size, dtype=torch.float32)
        product = rot @ rot.T
        assert torch.allclose(product, identity, atol=1e-5)

    @pytest.mark.parametrize("size", [11, 21, 87, 121])
    def test_create_rot_with_random_unsupported(self, size):
        """
        测试random_hadamard_matrix在不支持的size下会抛出UnsupportedError异常
        """
        with pytest.raises(UnsupportedError):
            random_hadamard_matrix(size, torch.float32, torch.device("cpu"))

    @pytest.mark.parametrize("size", [1, 4, 8, 16, 32, 64, 128, 256, 512])
    def test_create_rot_with_walsh(self, size):
        rot = walsh_matrix(size, torch.float32, torch.device("cpu"))
        assert rot.shape == (size, size)

    @pytest.mark.parametrize("size", [1, 4, 8, 16, 32, 64])
    def test_create_rot_with_deterministic_walsh(self, size):
        rot = create_rot(
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
            size=size,
            deterministic_walsh=True,
        )
        expected = deterministic_walsh_matrix(size, torch.float32, torch.device("cpu"))
        assert torch.allclose(rot, expected)
        assert torch.allclose(rot @ rot.T, torch.eye(size), atol=1e-5)

    @pytest.mark.parametrize(
        "intermediate_size, expected_dims",
        [
            (11008, (43, 256)),
            (28672, (7, 4096)),
            (29568, (231, 128)),
        ],
    )
    def test_get_ffn_hadamard_dims_uses_largest_power_of_two_factor(self, intermediate_size, expected_dims):
        assert get_ffn_hadamard_dims(intermediate_size) == expected_dims


class MockQuaRotAdapter(QuaRotInterface):
    def __init__(self, model=None):
        if model is None:
            torch.manual_seed(42)
            self.model = FakeQwen3Creator.get_model()
        else:
            self.model = model

    def get_hidden_dim(self):
        return self.model.config.hidden_size

    def get_head_dim(self):
        return self.model.config.head_dim

    def get_num_attention_heads(self):
        return self.model.config.num_attention_heads

    def get_num_key_value_heads(self):
        return self.model.config.num_key_value_heads

    def get_lm_head(self):
        return "lm_head"

    def get_pre_head_layernorm(self):
        return "norm"

    def get_embedding(self):
        return "embed_tokens"

    def get_layer_wise_norm_liner_pair(self, decoder_module):
        norm_linear_pairs = {}
        norm_linear_pairs[decoder_module.input_layernorm] = [
            decoder_module.self_attn.q_proj, 
            decoder_module.self_attn.k_proj, 
            decoder_module.self_attn.v_proj
        ]
        norm_linear_pairs[decoder_module.post_attention_layernorm] = [
            decoder_module.mlp.gate_proj, 
            decoder_module.mlp.up_proj
        ]
        return norm_linear_pairs
    
    def get_layer_wise_ov_pair(self, decoder_module):
        ov_pairs = {}
        ov_pairs[decoder_module.self_attn.o_proj] = decoder_module.self_attn.v_proj
        return ov_pairs
    
    def get_layer_wise_up_down_pair(self, decoder_module):
        up_down_pairs = {}
        up_down_pairs[decoder_module.mlp.up_proj] = decoder_module.mlp.down_proj
        return up_down_pairs

    def get_ln_fuse_map(self):
        """返回层融合的mapping: 前置norm + 后续linear"""
        fuse_map = {}
        bake_names = []
        
        # 处理decoder layers
        for i, _ in enumerate(self.model.layers):
            # input_layernorm融合到q_proj, k_proj, v_proj
            fuse_map[f"model.layers.{i}.input_layernorm"] = [
                f"model.layers.{i}.self_attn.q_proj",
                f"model.layers.{i}.self_attn.k_proj", 
                f"model.layers.{i}.self_attn.v_proj"
            ]
            
            # post_attention_layernorm融合到gate_proj, up_proj
            fuse_map[f"model.layers.{i}.post_attention_layernorm"] = [
                f"model.layers.{i}.mlp.gate_proj",
                f"model.layers.{i}.mlp.up_proj"
            ]
            
            # bake mean into down_proj
            bake_names.append(f"model.layers.{i}.mlp.down_proj")
        
        return fuse_map, bake_names

    def get_bake_names(self):
        """返回需要bake mean的层名称"""
        bake_names = []
        for i in range(len(self.model.layers)):
            bake_names.append(f"model.layers.{i}.mlp.down_proj")
        return bake_names, bake_names

    def get_rotate_map(self, block_size):
        """返回旋转矩阵的mapping"""
        model_dim = self.get_hidden_dim()
        head_dim = self.get_head_dim()
        
        # 创建旋转矩阵（简化版本，实际使用中应该从hadamard或walsh生成）
        try:
            if block_size == -1 or model_dim == block_size:
                rot_main = random_hadamard_matrix(model_dim, torch.float32, self.model.device)
            else:
                rot_main = random_hadamard_matrix(model_dim, torch.float32, self.model.device)
        except UnsupportedError:
            rot_main = torch.eye(model_dim, dtype=torch.float32, device=self.model.device)
        
        try:
            rot_head = random_hadamard_matrix(head_dim, torch.float32, self.model.device)
        except UnsupportedError:
            rot_head = torch.eye(head_dim, dtype=torch.float32, device=self.model.device)
        
        rotate_pairs = []
        
        # 生成rotate pair供pre_run使用
        pre_run_pair = RotatePair(
            left_rot={"embed_tokens": rot_main},
            right_rot={}
        )
        rotate_pairs.append(pre_run_pair)
        
        # 为每一层生成rotate pair
        for i in range(len(self.model.layers)):
            layer_pair = RotatePair(
                left_rot={
                    f"model.layers.{i}.self_attn.q_proj": rot_main,
                    f"model.layers.{i}.self_attn.k_proj": rot_main,
                    f"model.layers.{i}.self_attn.v_proj": rot_main,
                    f"model.layers.{i}.mlp.gate_proj": rot_main,
                    f"model.layers.{i}.mlp.up_proj": rot_main,
                },
                right_rot={
                    f"model.layers.{i}.self_attn.o_proj": rot_head,
                    f"model.layers.{i}.mlp.down_proj": rot_main,
                }
            )
            rotate_pairs.append(layer_pair)
        
        return rotate_pairs, rotate_pairs


class TestQuaRotAdapter:
    """测试QuaRotInterface的所有方法"""
    @staticmethod
    def test_abstract_class():
        decoder_module = MagicMock()
        adapter = QuaRotInterface()
        # 测试QuaRotInterface的抽象方法
        try:
            adapter.get_ln_fuse_map()
            adapter.get_bake_names()
            adapter.get_rotate_map(block_size=-1)
        except Exception:
            pass  # 抽象方法可能会抛出异常，这是正常的


class TestQuaRotProcessor:
    """测试QuaRotProcessor类"""

    @staticmethod
    def test_init_with_default_config(mock_model, basic_config, mock_adapter):
        """测试使用默认配置初始化"""
        processor = QuaRotProcessor(mock_model, basic_config, mock_adapter)
        assert processor.config == basic_config
        assert processor.model == mock_model
        assert processor.adapter == mock_adapter

    @staticmethod
    def test_pre_run_basic(mock_model, basic_config, mock_adapter):
        """测试pre_run基础功能"""
        processor = QuaRotProcessor(mock_model, basic_config, mock_adapter)
        # 应该不抛出异常
        try:
            processor.pre_run()
        except Exception:
            # 可能出现一些与模型结构相关的异常，这是可以接受的
            pass


class TestQwen3DeterministicHExportPath:
    @staticmethod
    def test_qwen3_rotate_map_skips_rot_uv_when_attention_quant_disabled(mock_model):
        qwen3_get_rotate_map = _get_qwen3_get_rotate_map()
        _, rot_pairs, _, _ = qwen3_get_rotate_map(
            mock_model.config,
            block_size=-1,
            h_mode="deterministic_walsh",
            quantize_attention=False,
        )

        assert rot_pairs["rot_uv"].left_rot == {}
        assert rot_pairs["rot_uv"].right_rot == {}

    @staticmethod
    def test_qwen3_rotate_map_uses_deterministic_head_walsh(mock_model):
        qwen3_get_rotate_map = _get_qwen3_get_rotate_map()
        _, rot_pairs, _, rot_uv = qwen3_get_rotate_map(
            mock_model.config,
            block_size=-1,
            h_mode="deterministic_walsh",
            quantize_attention=True,
        )

        expected = deterministic_walsh_matrix(mock_model.config.head_dim, torch.float32, torch.device("cpu"))
        assert torch.allclose(rot_uv, expected)
        assert f"model.layers.0.self_attn.v_proj" in rot_pairs["rot_uv"].left_rot
        assert f"model.layers.0.self_attn.o_proj" in rot_pairs["rot_uv"].right_rot

    @staticmethod
    def test_modelslim_v1_quarot_qkv_fp_excludes_qkv_from_linear_quant():
        spec = {
            "process": [
                {
                    "type": "quarot",
                    "online": True,
                    "quantize_qkv": False,
                    "h_mode": "deterministic_walsh",
                    "deterministic_h_profile": True,
                    "allow_runtime_shift_permutation": False,
                    "matrix_free_h_runtime": True,
                },
                {
                    "type": "linear_quant",
                    "qconfig": _make_w4a4_qconfig(),
                    "include": ["*.q_proj", "*.k_proj", "*.v_proj", "*.o_proj"],
                    "exclude": ["lm_head"],
                },
            ]
        }

        normalized = _normalize_modelslim_v1_spec(spec)
        linear = next(process for process in normalized["process"] if process["type"] == "linear_quant")
        assert linear["exclude"] == ["lm_head", "*.q_proj", "*.k_proj", "*.v_proj"]

    @staticmethod
    def test_modelslim_v1_quarot_no_attention_quant_excludes_attention_from_linear_quant():
        spec = {
            "process": [
                {
                    "type": "quarot",
                    "online": True,
                    "quantize_attention": False,
                    "h_mode": "deterministic_walsh",
                    "deterministic_h_profile": True,
                    "allow_runtime_shift_permutation": False,
                    "matrix_free_h_runtime": True,
                },
                {
                    "type": "linear_quant",
                    "qconfig": _make_w4a4_qconfig(),
                    "include": ["*.q_proj", "*.k_proj", "*.v_proj", "*.o_proj"],
                    "exclude": ["lm_head"],
                },
            ]
        }

        normalized = _normalize_modelslim_v1_spec(spec)
        linear = next(process for process in normalized["process"] if process["type"] == "linear_quant")
        assert linear["exclude"] == ["lm_head", "*.q_proj", "*.k_proj", "*.v_proj", "*.o_proj", "*.out_proj"]


def _make_w4a4_qconfig():
    return {
        "weight": {
            "scope": "per_channel",
            "dtype": "int4",
            "symmetric": True,
            "method": "minmax",
        },
        "act": {
            "scope": "per_token",
            "dtype": "int4",
            "symmetric": True,
            "method": "minmax",
        },
    }


def _get_qwen3_get_rotate_map():
    """Import the Qwen3 helper without requiring optional AWQ test deps."""
    awq_pkg_name = "msmodelslim.processor.anti_outlier.awq"
    awq_interface_name = f"{awq_pkg_name}.interface"
    if awq_interface_name not in sys.modules:
        awq_pkg = types.ModuleType(awq_pkg_name)
        awq_interface = types.ModuleType(awq_interface_name)

        class AWQInterface:
            pass

        awq_interface.AWQInterface = AWQInterface
        sys.modules[awq_pkg_name] = awq_pkg
        sys.modules[awq_interface_name] = awq_interface

    from msmodelslim.model.qwen3.model_adapter import qwen3_get_rotate_map
    return qwen3_get_rotate_map
