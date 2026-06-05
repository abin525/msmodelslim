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
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import torch
except ModuleNotFoundError as e:
    raise unittest.SkipTest("torch is not installed; skip internvl3_5_moe adapter unit tests") from e

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig
from msmodelslim.utils.exception import InvalidModelError

try:
    from msmodelslim.model.internvl3_5_moe.model_adapter import InternVL3_5MoeModelAdapter

    _INTERNVL3_5_MOE_IMPORT_OK = True
except Exception:
    InternVL3_5MoeModelAdapter = None
    _INTERNVL3_5_MOE_IMPORT_OK = False


class DummyVisionConfig:
    def __init__(self, image_size=448, patch_size=14, num_hidden_layers=24):
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_hidden_layers = num_hidden_layers


class DummyLLMConfig:
    def __init__(
        self,
        num_hidden_layers=3,
        hidden_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        mlp_only_layers=None,
        decoder_sparse_step=1,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.use_cache = True
        self._attn_implementation = None
        self.num_experts = num_experts
        self.mlp_only_layers = mlp_only_layers or []
        self.decoder_sparse_step = decoder_sparse_step


class DummyConfig:
    """Minimal config stub for InternVL3_5MoeModelAdapter UT."""

    def __init__(
        self,
        num_hidden_layers=3,
        hidden_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        image_size=448,
        patch_size=14,
        force_image_size=448,
        downsample_ratio=0.5,
        num_experts=4,
        mlp_only_layers=None,
        decoder_sparse_step=1,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.force_image_size = force_image_size
        self.downsample_ratio = downsample_ratio
        self.vision_config = DummyVisionConfig(
            image_size=image_size,
            patch_size=patch_size,
            num_hidden_layers=24,
        )
        self.llm_config = DummyLLMConfig(
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            num_experts=num_experts,
            mlp_only_layers=mlp_only_layers,
            decoder_sparse_step=decoder_sparse_step,
        )


def _make_adapter(model_type="InternVL3_5-MoE-8B", model_path="."):
    """Create adapter with config loading mocked."""
    with patch(
        "msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained",
        return_value=DummyConfig(),
    ):
        return InternVL3_5MoeModelAdapter(model_type, Path(model_path), trust_remote_code=False)


# ==================== 基础接口测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGetModelType(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的get_model_type方法"""

    def test_get_model_type_with_valid_type_when_called_then_return_model_type(self):
        """正常：应返回初始化时的model_type"""
        adapter = _make_adapter("InternVL3_5-MoE-8B")
        adapter.model_type = "InternVL3_5-MoE-8B"
        result = adapter.get_model_type()
        self.assertEqual(result, "InternVL3_5-MoE-8B")


@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGetModelPedigree(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的get_model_pedigree方法"""

    def test_get_model_pedigree_when_called_then_return_internvl3_5_moe(self):
        """正常：应返回internvl3_5_moe谱系标识"""
        adapter = _make_adapter()
        result = adapter.get_model_pedigree()
        self.assertEqual(result, "internvl3_5_moe")


@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGetLayerWiseOffloadDevice(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的get_layer_wise_offload_device方法"""

    def test_get_layer_wise_offload_device_when_called_then_return_meta(self):
        """正常：应返回meta设备"""
        adapter = _make_adapter()
        result = adapter.get_layer_wise_offload_device()
        self.assertEqual(result, "meta")


# ==================== enable_kv_cache 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterEnableKvCache(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的enable_kv_cache方法"""

    def test_enable_kv_cache_with_need_cache_true_when_called_then_set_use_cache(self):
        """正常：need_kv_cache为True时应启用缓存"""
        adapter = _make_adapter()
        model = SimpleNamespace(config=SimpleNamespace(llm_config=SimpleNamespace(use_cache=False)))

        adapter.enable_kv_cache(model, True)

        self.assertTrue(model.config.llm_config.use_cache)

    def test_enable_kv_cache_with_need_cache_false_when_called_then_disable_cache(self):
        """边界：need_kv_cache为False时应禁用缓存"""
        adapter = _make_adapter()
        model = SimpleNamespace(config=SimpleNamespace(llm_config=SimpleNamespace(use_cache=True)))

        adapter.enable_kv_cache(model, False)

        self.assertFalse(model.config.llm_config.use_cache)


# ==================== num_image_token 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterNumImageToken(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的num_image_token属性"""

    def test_num_image_token_with_default_config_when_accessed_then_return_correct_value(self):
        """正常：应正确计算image token数量"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            force_image_size=448,
            image_size=448,
            patch_size=14,
            downsample_ratio=0.5,
        )
        expected = int((448 // 14) ** 2 * (0.5**2))
        self.assertEqual(adapter.num_image_token, expected)

    def test_num_image_token_with_force_image_size_when_accessed_then_use_force_image_size(self):
        """边界：force_image_size存在时应使用force_image_size"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            force_image_size=896,
            image_size=448,
            patch_size=14,
            downsample_ratio=0.5,
        )
        expected = int((896 // 14) ** 2 * (0.5**2))
        self.assertEqual(adapter.num_image_token, expected)

    def test_num_image_token_with_no_force_image_size_when_accessed_then_use_vision_config(self):
        """边界：force_image_size为None时应使用vision_config.image_size"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            force_image_size=None,
            image_size=448,
            patch_size=14,
            downsample_ratio=0.5,
        )
        adapter.config.force_image_size = None
        expected = int((448 // 14) ** 2 * (0.5**2))
        self.assertEqual(adapter.num_image_token, expected)


# ==================== _is_moe_layer 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterIsMoeLayer(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的_is_moe_layer方法"""

    def test_is_moe_layer_with_moe_layer_when_called_then_return_true(self):
        """正常：满足MoE条件的层应返回True"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            num_hidden_layers=6,
            mlp_only_layers=[0],
            decoder_sparse_step=1,
        )
        # layer 1: not in mlp_only_layers and (1+1) % 1 == 0 -> True
        self.assertTrue(adapter._is_moe_layer(1))

    def test_is_moe_layer_with_mlp_only_layer_when_called_then_return_false(self):
        """边界：在mlp_only_layers中的层应返回False"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            num_hidden_layers=6,
            mlp_only_layers=[0, 1],
            decoder_sparse_step=1,
        )
        self.assertFalse(adapter._is_moe_layer(0))
        self.assertFalse(adapter._is_moe_layer(1))

    def test_is_moe_layer_with_non_moe_step_when_called_then_return_false(self):
        """边界：不满足decoder_sparse_step条件的层应返回False"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            num_hidden_layers=6,
            mlp_only_layers=[],
            decoder_sparse_step=2,
        )
        # layer 0: (0+1) % 2 = 1 != 0 -> False
        self.assertFalse(adapter._is_moe_layer(0))
        # layer 1: (1+1) % 2 = 0 -> True
        self.assertTrue(adapter._is_moe_layer(1))
        # layer 2: (2+1) % 2 = 1 != 0 -> False
        self.assertFalse(adapter._is_moe_layer(2))


# ==================== generate_model_visit 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGenerateModelVisit(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的generate_model_visit方法"""

    def test_generate_model_visit_with_valid_model_when_called_then_yield_vision_then_layers(self):
        """正常：应先yield vision_model再yield decoder layers"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=2)

        mock_vision = MagicMock()
        mock_layer0 = MagicMock()
        mock_layer1 = MagicMock()
        model = MagicMock()
        model.vision_model = mock_vision

        def mock_generate_decoder_layer(_m):
            yield "language_model.model.layers.0", mock_layer0
            yield "language_model.model.layers.1", mock_layer1

        adapter.generate_decoder_layer = MagicMock(side_effect=mock_generate_decoder_layer)

        def mock_visit_func(_m, transformer_blocks=None):
            for name, layer in transformer_blocks:
                yield ProcessRequest(name=name, module=layer, args=(), kwargs={})

        with patch(
            "msmodelslim.model.internvl3_5_moe.model_adapter.generated_decoder_layer_visit_func",
            side_effect=mock_visit_func,
        ):
            requests = list(adapter.generate_model_visit(model))

        self.assertGreaterEqual(len(requests), 1)
        self.assertEqual(requests[0].name, "vision_model")
        self.assertIs(requests[0].module, mock_vision)
        decoder_requests = [r for r in requests[1:] if r.name.startswith("language_model.model.layers")]
        self.assertEqual(len(decoder_requests), 2)


# ==================== generate_model_forward 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGenerateModelForward(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的generate_model_forward方法"""

    def setUp(self):
        self.model_type = "InternVL3_5-MoE-8B"
        self.model_path = Path(".")

    def _build_model_and_adapter(self, num_hidden_layers=2):
        adapter = _make_adapter(self.model_type, self.model_path)
        adapter.config = DummyConfig(num_hidden_layers=num_hidden_layers)
        adapter._img_context_token_id = 100

        mock_layer0 = MagicMock()
        mock_layer1 = MagicMock()

        model = MagicMock()
        model.vision_model = MagicMock()
        # Make vision_model.parameters() return a real tensor so .dtype works
        param = torch.zeros(1)
        model.vision_model.parameters.return_value = iter([param])
        model.language_model.get_input_embeddings.return_value = MagicMock(return_value=torch.randn(1, 10, 128))
        model.language_model.model.rotary_emb = MagicMock(return_value=(torch.randn(1, 10, 16), torch.randn(1, 10, 16)))
        model.pixel_shuffle = MagicMock(return_value=torch.randn(1, 4, 128))
        model.mlp1 = MagicMock(return_value=torch.randn(1, 4, 128))
        model.downsample_ratio = 0.5

        def mock_generate_decoder_layer(_m):
            yield "language_model.model.layers.0", mock_layer0
            yield "language_model.model.layers.1", mock_layer1

        adapter.generate_decoder_layer = MagicMock(side_effect=mock_generate_decoder_layer)
        return adapter, model, mock_layer0, mock_layer1

    def test_generate_model_forward_with_list_inputs_when_called_then_process_first_sample(self):
        """正常：list输入时应处理第一个sample"""
        adapter, model, _, _ = self._build_model_and_adapter()
        sample = {
            "pixel_values": None,
            "input_ids": torch.randint(0, 1000, (1, 10)),
            "attention_mask": torch.ones(1, 10, dtype=torch.long),
        }

        with patch("msmodelslim.model.internvl3_5_moe.model_adapter.create_causal_mask", return_value=None):
            gen = adapter.generate_model_forward(model, [sample])
            first_req = next(gen)
            # When pixel_values is None, should skip vision_model and go directly to decoder layers
            self.assertEqual(first_req.name, "language_model.model.layers.0")

    def test_generate_model_forward_with_dict_inputs_when_called_then_use_single_sample(self):
        """边界：非list输入时应直接使用单个sample"""
        adapter, model, _, _ = self._build_model_and_adapter(num_hidden_layers=1)
        adapter.generate_decoder_layer = MagicMock(
            side_effect=lambda _m: iter([("language_model.model.layers.0", MagicMock())])
        )
        sample = {
            "pixel_values": None,
            "input_ids": torch.randint(0, 1000, (1, 10)),
            "attention_mask": torch.ones(1, 10, dtype=torch.long),
        }

        with patch("msmodelslim.model.internvl3_5_moe.model_adapter.create_causal_mask", return_value=None):
            gen = adapter.generate_model_forward(model, sample)
            first_req = next(gen)
            # When pixel_values is None, should skip vision_model and go directly to decoder layers
            self.assertEqual(first_req.name, "language_model.model.layers.0")

    def test_generate_model_forward_with_pixel_values_when_called_then_yield_vision_model(self):
        """正常：有pixel_values时应先yield vision_model处理"""
        adapter, model, _, _ = self._build_model_and_adapter()
        sample = {
            "pixel_values": torch.randn(1, 3, 448, 448),
            "input_ids": torch.randint(0, 1000, (1, 10)),
            "attention_mask": torch.ones(1, 10, dtype=torch.long),
            "image_flags": torch.tensor([[1]], dtype=torch.long),
        }

        with patch("msmodelslim.model.internvl3_5_moe.model_adapter.create_causal_mask", return_value=None):
            gen = adapter.generate_model_forward(model, sample)
            first_req = next(gen)
            self.assertEqual(first_req.name, "vision_model")


# ==================== generate_decoder_layer 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGenerateDecoderLayer(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的generate_decoder_layer方法"""

    def test_generate_decoder_layer_with_valid_model_when_called_then_yield_layer_names(self):
        """正常：应按层索引yield layer名称与模块"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=3)
        dummy_model = MagicMock()
        adapter._load_decoder_if_not_exist = MagicMock(side_effect=lambda _m, _n, i: f"layer-{i}")

        items = list(adapter.generate_decoder_layer(dummy_model))

        self.assertEqual(
            items,
            [
                ("language_model.model.layers.0", "layer-0"),
                ("language_model.model.layers.1", "layer-1"),
                ("language_model.model.layers.2", "layer-2"),
            ],
        )
        self.assertEqual(adapter._load_decoder_if_not_exist.call_count, 3)

    def test_generate_decoder_layer_with_zero_layers_when_called_then_yield_nothing(self):
        """边界：num_hidden_layers为0时不应yield任何层"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=0)
        adapter._load_decoder_if_not_exist = MagicMock()

        items = list(adapter.generate_decoder_layer(MagicMock()))

        self.assertEqual(items, [])
        adapter._load_decoder_if_not_exist.assert_not_called()


# ==================== _load_decoder_if_not_exist 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterLoadDecoderIfNotExist(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的_load_decoder_if_not_exist方法"""

    def test_load_decoder_if_not_exist_when_layer_already_loaded_then_return_existing(self):
        """正常：层已加载时应直接返回现有层"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=2)

        existing_layer = MagicMock()
        existing_layer.input_layernorm = MagicMock()
        existing_layer.input_layernorm.weight = MagicMock()
        existing_layer.input_layernorm.weight.device = torch.device("cpu")

        model = MagicMock()
        model.get_submodule = MagicMock(return_value=existing_layer)

        result = adapter._load_decoder_if_not_exist(model, "language_model.model.layers.0", 0)

        self.assertIs(result, existing_layer)

    def test_load_decoder_if_not_exist_when_layer_on_meta_then_create_and_load(self):
        """边界：层在meta设备上时应重新创建并加载"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=2)
        adapter._model_torch_dtype = torch.float32

        meta_layer = MagicMock()
        weight_mock = MagicMock()
        type(weight_mock).device = property(lambda self: (_ for _ in ()).throw(RuntimeError("meta device")))
        meta_layer.input_layernorm.weight = weight_mock

        model = MagicMock()
        model.get_submodule = MagicMock(return_value=meta_layer)
        mock_module_list = []
        model.language_model.model.layers = mock_module_list

        mock_decoder = MagicMock()
        mock_decoder.eval = MagicMock(return_value=mock_decoder)

        with patch(
            "msmodelslim.model.internvl3_5_moe.model_adapter.Qwen3MoeDecoderLayer",
            return_value=mock_decoder,
        ):
            with patch.object(adapter, "_get_state_dict", return_value={"weight": torch.randn(1)}):
                with patch.object(torch.nn.Linear, "reset_parameters", lambda self: None):
                    result = adapter._load_decoder_if_not_exist(model, "language_model.model.layers.0", 0)

        self.assertIs(result, mock_decoder)
        mock_decoder.load_state_dict.assert_called_once()

    def test_load_decoder_if_not_exist_when_layer_missing_then_append_to_module_list(self):
        """异常：层不存在时应创建并追加到module_list"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=2)
        adapter._model_torch_dtype = torch.float32

        model = MagicMock()
        model.get_submodule = MagicMock(side_effect=AttributeError("no such module"))
        mock_module_list = []
        model.language_model.model.layers = mock_module_list

        mock_decoder = MagicMock()
        mock_decoder.eval = MagicMock(return_value=mock_decoder)

        with patch(
            "msmodelslim.model.internvl3_5_moe.model_adapter.Qwen3MoeDecoderLayer",
            return_value=mock_decoder,
        ):
            with patch.object(adapter, "_get_state_dict", return_value={"weight": torch.randn(1)}):
                with patch.object(torch.nn.Linear, "reset_parameters", lambda self: None):
                    result = adapter._load_decoder_if_not_exist(model, "language_model.model.layers.0", 0)

        self.assertIs(result, mock_decoder)
        self.assertIn(mock_decoder, mock_module_list)

    def test_load_decoder_if_not_exist_when_index_exists_then_replace_layer(self):
        """边界：module_list已有该索引时应替换层"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=2)
        adapter._model_torch_dtype = torch.float32

        model = MagicMock()
        model.get_submodule = MagicMock(side_effect=AttributeError("no such module"))
        old_layer = MagicMock()
        mock_module_list = [old_layer]
        model.language_model.model.layers = mock_module_list

        mock_decoder = MagicMock()
        mock_decoder.eval = MagicMock(return_value=mock_decoder)

        with patch(
            "msmodelslim.model.internvl3_5_moe.model_adapter.Qwen3MoeDecoderLayer",
            return_value=mock_decoder,
        ):
            with patch.object(adapter, "_get_state_dict", return_value={"weight": torch.randn(1)}):
                with patch.object(torch.nn.Linear, "reset_parameters", lambda self: None):
                    result = adapter._load_decoder_if_not_exist(model, "language_model.model.layers.0", 0)

        self.assertIs(result, mock_decoder)
        self.assertEqual(mock_module_list[0], mock_decoder)


# ==================== _get_weight_map 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGetWeightMap(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的_get_weight_map方法"""

    def test_get_weight_map_with_valid_index_when_called_then_return_weight_map(self):
        """正常：应从index.json加载weight_map"""
        adapter = _make_adapter()
        index_data = {
            "weight_map": {
                "model.layers.0.weight": "model-00001.safetensors",
                "model.layers.1.weight": "model-00002.safetensors",
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            adapter.model_path = tmpdir
            with patch("msmodelslim.model.internvl3_5_moe.model_adapter.json_safe_load", return_value=index_data):
                adapter._get_weight_map.cache_clear()
                result = adapter._get_weight_map()

        self.assertEqual(result["model.layers.0.weight"], "model-00001.safetensors")
        self.assertEqual(result["model.layers.1.weight"], "model-00002.safetensors")


# ==================== _get_state_dict 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGetStateDict(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的_get_state_dict方法"""

    def test_get_state_dict_with_valid_weights_when_called_then_load_tensors(self):
        """正常：应从safetensors加载权重"""
        adapter = _make_adapter()
        adapter.model_path = "."
        linear = torch.nn.Linear(4, 8)
        weight_map = {"weight": "model.safetensors", "bias": "model.safetensors"}
        mock_tensor = torch.randn(8, 4)
        mock_bias = torch.randn(8)

        with patch.object(adapter, "_get_weight_map", return_value=weight_map):
            with patch("msmodelslim.model.internvl3_5_moe.model_adapter.safe_open") as mock_safe_open:
                mock_f = MagicMock()
                mock_f.get_tensor = lambda name: mock_tensor if name == "weight" else mock_bias
                mock_safe_open.return_value.__enter__ = MagicMock(return_value=mock_f)
                mock_safe_open.return_value.__exit__ = MagicMock(return_value=False)
                with patch(
                    "msmodelslim.model.internvl3_5_moe.model_adapter.get_valid_read_path",
                    side_effect=lambda p, *a, **k: p,
                ):
                    result = adapter._get_state_dict(linear, prefix="")

        self.assertIn("weight", result)
        self.assertIn("bias", result)
        self.assertEqual(result["weight"].shape, (8, 4))

    def test_get_state_dict_with_param_not_in_weight_map_when_called_then_skip_param(self):
        """边界：weight_map中不存在的参数应被跳过"""
        adapter = _make_adapter()
        adapter.model_path = "."
        linear = torch.nn.Linear(4, 8)

        with patch.object(adapter, "_get_weight_map", return_value={}):
            result = adapter._get_state_dict(linear, prefix="")

        self.assertEqual(result, {})


# ==================== get_adapter_config_for_subgraph 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGetAdapterConfigForSubgraph(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的get_adapter_config_for_subgraph方法"""

    def test_get_adapter_config_for_subgraph_with_valid_layers_when_called_then_return_configs(self):
        """正常：每层应生成2个AdapterConfig（1 norm-linear + 1 ov）"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=2)

        result = adapter.get_adapter_config_for_subgraph()

        self.assertIsInstance(result, list)
        # MoE版每层只有 norm-linear + ov = 2个config
        self.assertEqual(len(result), 4)  # 2 layers * 2 configs each

        first_config = result[0]
        self.assertIsInstance(first_config, AdapterConfig)
        self.assertEqual(first_config.subgraph_type, "norm-linear")

        ov_config = result[1]
        self.assertEqual(ov_config.subgraph_type, "ov")
        self.assertEqual(ov_config.extra_config.get("group_method"), "max")

    def test_get_adapter_config_for_subgraph_with_zero_layers_when_called_then_return_empty_list(self):
        """边界：num_hidden_layers为0时应返回空列表"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=0)

        result = adapter.get_adapter_config_for_subgraph()

        self.assertEqual(result, [])


# ==================== get_ln_fuse_map 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGetLnFuseMap(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的get_ln_fuse_map方法"""

    def test_get_ln_fuse_map_with_valid_config_when_called_then_return_fused_map(self):
        """正常：应返回空pre_run和包含layer映射的fused_map"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=2, num_experts=4)

        pre_run, fused_map = adapter.get_ln_fuse_map()

        self.assertEqual(pre_run, {})
        self.assertIn("language_model.model.layers.0.input_layernorm", fused_map)
        self.assertIn("language_model.model.layers.0.post_attention_layernorm", fused_map)
        self.assertIn("language_model.model.norm", fused_map)
        self.assertEqual(fused_map["language_model.model.norm"], ["language_model.lm_head"])

    def test_get_ln_fuse_map_with_experts_when_called_then_include_expert_projections(self):
        """正常：MoE层的post_attention_layernorm应包含专家投影"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=1, num_experts=2)

        _, fused_map = adapter.get_ln_fuse_map()

        post_attn_key = "language_model.model.layers.0.post_attention_layernorm"
        self.assertIn(post_attn_key, fused_map)
        # 应包含 expert 0 和 1 的 gate_proj 和 up_proj
        self.assertIn("language_model.model.layers.0.mlp.experts.0.gate_proj", fused_map[post_attn_key])
        self.assertIn("language_model.model.layers.0.mlp.experts.0.up_proj", fused_map[post_attn_key])
        self.assertIn("language_model.model.layers.0.mlp.experts.1.gate_proj", fused_map[post_attn_key])
        self.assertIn("language_model.model.layers.0.mlp.experts.1.up_proj", fused_map[post_attn_key])
        # 还应包含 router gate
        self.assertIn("language_model.model.layers.0.mlp.gate", fused_map[post_attn_key])

    def test_get_ln_fuse_map_with_zero_layers_when_called_then_return_norm_only(self):
        """边界：0层时仅包含model.norm映射"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=0)

        _, fused_map = adapter.get_ln_fuse_map()

        self.assertEqual(list(fused_map.keys()), ["language_model.model.norm"])


# ==================== get_bake_names 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGetBakeNames(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的get_bake_names方法"""

    def test_get_bake_names_when_called_then_return_empty_lists(self):
        """正常：应返回空bake列表"""
        adapter = _make_adapter()

        pre_run_bake, bake_names = adapter.get_bake_names()

        self.assertEqual(pre_run_bake, [])
        self.assertEqual(bake_names, [])


# ==================== get_rotate_map 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterGetRotateMap(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的get_rotate_map方法"""

    def test_get_rotate_map_with_valid_config_when_called_then_return_pre_run_and_pairs(self):
        """正常：应返回pre_run列表和rotate_pairs列表"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            num_hidden_layers=2,
            hidden_size=128,
            num_attention_heads=8,
            head_dim=16,
            num_experts=4,
        )

        pre_run_list, rot_pairs_list = adapter.get_rotate_map(block_size=8)

        self.assertIsInstance(pre_run_list, list)
        self.assertEqual(len(pre_run_list), 1)
        self.assertTrue(hasattr(pre_run_list[0], "left_rot") or hasattr(pre_run_list[0], "right_rot"))
        self.assertIsInstance(rot_pairs_list, list)
        self.assertGreater(len(rot_pairs_list), 0)

    def test_get_rotate_map_with_experts_when_called_then_include_expert_projections(self):
        """正常：应包含MoE专家的旋转配置"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            num_hidden_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            head_dim=16,
            num_experts=2,
        )

        pre_run_list, rot_pairs_list = adapter.get_rotate_map(block_size=4)

        rot_pair = rot_pairs_list[0]
        # 应包含专家投影
        self.assertIn("language_model.model.layers.0.mlp.experts.0.gate_proj", rot_pair.right_rot)
        self.assertIn("language_model.model.layers.0.mlp.experts.0.up_proj", rot_pair.right_rot)
        self.assertIn("language_model.model.layers.0.mlp.experts.0.down_proj", rot_pair.left_rot)
        self.assertIn("language_model.model.layers.0.mlp.experts.1.gate_proj", rot_pair.right_rot)
        # 应包含 router gate
        self.assertIn("language_model.model.layers.0.mlp.gate", rot_pair.right_rot)

    def test_get_rotate_map_pre_run_when_called_then_contain_embed_tokens_and_mlp1(self):
        """正常：pre_run应包含embed_tokens和mlp1.3的旋转配置"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            num_hidden_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            head_dim=16,
            num_experts=2,
        )

        pre_run_list, _ = adapter.get_rotate_map(block_size=4)
        pre_run = pre_run_list[0]

        self.assertIn("language_model.model.embed_tokens", pre_run.right_rot)
        self.assertIn("mlp1.3", pre_run.left_rot)


# ==================== init_model 测试 ====================
@unittest.skipUnless(_INTERNVL3_5_MOE_IMPORT_OK, "InternVL3.5 MoE dependencies are not available for import")
class TestInternVL3_5MoeModelAdapterInitModel(unittest.TestCase):
    """测试InternVL3_5MoeModelAdapter的init_model方法"""

    def test_init_model_with_valid_env_when_called_then_load_and_restore_layers(self):
        """正常：应加载模型并恢复num_hidden_layers"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=5)
        origin_layers = adapter.config.llm_config.num_hidden_layers

        mock_model = MagicMock()
        mock_model.eval.return_value = mock_model
        mock_model.load_state_dict.return_value = ([], [])  # (missing, unexpected)

        with (
            patch(
                "msmodelslim.model.internvl3_5_moe.model_adapter.get_valid_read_path",
                side_effect=lambda p, *a, **k: p,
            ),
            patch("msmodelslim.model.internvl3_5_moe.model_adapter.AutoModel") as mock_cls,
            patch.object(adapter, "_get_state_dict", return_value={}),
        ):
            mock_cls.from_pretrained.return_value = mock_model
            model = adapter.init_model(device=DeviceType.CPU)

        self.assertIs(model, mock_model)
        self.assertEqual(adapter.config.llm_config.num_hidden_layers, origin_layers)
        mock_model.load_state_dict.assert_called_once()

    def test_init_model_when_import_fails_then_raise_invalid_model_error(self):
        """异常：AutoModel加载失败时应抛出InvalidModelError"""
        adapter = _make_adapter()
        adapter.config = DummyConfig()

        with (
            patch(
                "msmodelslim.model.internvl3_5_moe.model_adapter.get_valid_read_path",
                side_effect=lambda p, *a, **k: p,
            ),
            patch("msmodelslim.model.internvl3_5_moe.model_adapter.AutoModel") as mock_cls,
        ):
            mock_cls.from_pretrained.side_effect = RuntimeError("load failed")
            with self.assertRaises(InvalidModelError):
                adapter.init_model(device=DeviceType.CPU)

    def test_init_model_when_config_has_attention_heads_when_called_then_copy_to_model_config(self):
        """正常：应将llm_config的attention heads复制到model.config"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=4,
        )

        mock_model = MagicMock()
        mock_model.eval.return_value = mock_model
        mock_model.load_state_dict.return_value = ([], [])  # (missing, unexpected)
        mock_model.config = SimpleNamespace(
            llm_config=adapter.config.llm_config,
            num_attention_heads=None,
            num_key_value_heads=None,
        )

        with (
            patch(
                "msmodelslim.model.internvl3_5_moe.model_adapter.get_valid_read_path",
                side_effect=lambda p, *a, **k: p,
            ),
            patch("msmodelslim.model.internvl3_5_moe.model_adapter.AutoModel") as mock_cls,
            patch.object(adapter, "_get_state_dict", return_value={}),
        ):
            mock_cls.from_pretrained.return_value = mock_model
            adapter.init_model(device=DeviceType.CPU)

        self.assertEqual(mock_model.config.num_attention_heads, 16)
        self.assertEqual(mock_model.config.num_key_value_heads, 4)
