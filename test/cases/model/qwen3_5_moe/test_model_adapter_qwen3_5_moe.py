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

import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import torch
except ModuleNotFoundError as e:
    raise unittest.SkipTest("torch is not installed; skip qwen3_5_moe adapter unit tests") from e

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.utils.exception import InvalidModelError, UnsupportedError


def _setup_transformers_mocks():
    if "transformers" not in sys.modules:
        try:
            import transformers  # noqa: F401
        except ImportError:
            sys.modules["transformers"] = types.ModuleType("transformers")

    transformers_mod = sys.modules["transformers"]
    if "transformers.masking_utils" not in sys.modules:
        masking_utils = types.ModuleType("transformers.masking_utils")
        masking_utils.create_causal_mask = MagicMock(return_value=torch.ones(1, 1, 10, 10))
        sys.modules["transformers.masking_utils"] = masking_utils
    setattr(transformers_mod, "masking_utils", sys.modules["transformers.masking_utils"])

    for attr in ("Qwen3_5MoeForConditionalGeneration", "Qwen3_5ForConditionalGeneration", "AutoProcessor"):
        if not hasattr(transformers_mod, attr):
            setattr(transformers_mod, attr, MagicMock(name=attr))


_setup_transformers_mocks()

try:
    from msmodelslim.model.qwen3_5_moe.model_adapter import (
        Qwen3_5ModelAdapter,
        default_dtype,
        remove_zero_and_shift,
    )
    from msmodelslim.model.qwen3_5_moe.moe_utils import Qwen3_5MoeSparseMoeBlockWithMLP

    _QWEN35_MOE_IMPORT_OK = True
except Exception:
    Qwen3_5ModelAdapter = None
    default_dtype = None
    remove_zero_and_shift = None
    Qwen3_5MoeSparseMoeBlockWithMLP = None
    _QWEN35_MOE_IMPORT_OK = False


class DummyTextConfig:
    def __init__(
        self,
        num_hidden_layers: int = 6,
        full_attention_interval: int = 2,
        hidden_size: int = 128,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 4,
        num_experts: int = 4,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.full_attention_interval = full_attention_interval
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_experts = num_experts


class DummyVisionConfig:
    def __init__(self, depth: int = 2):
        self.depth = depth


class DummyConfig:
    def __init__(
        self,
        num_hidden_layers: int = 6,
        full_attention_interval: int = 2,
        architectures=None,
        image_token_id: int = 151655,
    ):
        self.text_config = DummyTextConfig(
            num_hidden_layers=num_hidden_layers,
            full_attention_interval=full_attention_interval,
        )
        self.vision_config = DummyVisionConfig()
        self.architectures = architectures or ["Qwen3_5MoeForConditionalGeneration"]
        self.use_cache = True
        self.image_token_id = image_token_id


def _make_adapter(model_type="Qwen3.5-MoE-A3B", model_path="."):
    with patch(
        "msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained", return_value=DummyConfig()
    ):
        return Qwen3_5ModelAdapter(model_type, Path(model_path), trust_remote_code=False)


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestRemoveZeroAndShift(unittest.TestCase):
    """测试remove_zero_and_shift模块函数"""

    def test_remove_zero_and_shift_with_padding_when_called_then_shift_left(self):
        """正常：每行首个0前的元素应左移并在末尾补0"""
        matrix = torch.tensor([[1, 2, 0, 3], [4, 0, 5, 6]])

        result = remove_zero_and_shift(matrix)

        self.assertEqual(result.shape, matrix.shape)
        self.assertEqual(result[0, 0].item(), 1)
        self.assertEqual(result[0, 1].item(), 2)
        self.assertEqual(result[0, -1].item(), 0)

    def test_remove_zero_and_shift_with_no_padding_when_called_then_preserve_values(self):
        """边界：无padding零时仍保持形状"""
        matrix = torch.tensor([[1, 2, 3, 4]])

        result = remove_zero_and_shift(matrix)

        self.assertEqual(result.shape, (1, 4))


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestDefaultDtype(unittest.TestCase):
    """测试default_dtype上下文管理器"""

    def test_default_dtype_with_bfloat16_when_used_then_restore_original(self):
        """正常：退出上下文后应恢复原始dtype"""
        original = torch.get_default_dtype()

        with default_dtype(torch.float64):
            self.assertEqual(torch.get_default_dtype(), torch.float64)

        self.assertEqual(torch.get_default_dtype(), original)


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterGetModelType(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的get_model_type方法"""

    def test_get_model_type_when_initialized_then_return_model_type(self):
        """正常：应返回初始化时的model_type"""
        model_type = "Qwen3.5-MoE-A3B"
        adapter = _make_adapter(model_type)
        adapter.model_type = model_type

        self.assertEqual(adapter.get_model_type(), model_type)


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterGetModelPedigree(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的get_model_pedigree方法"""

    def test_get_model_pedigree_when_called_then_return_qwen3_5_moe(self):
        """正常：应返回qwen3_5_moe谱系标识"""
        adapter = _make_adapter()

        self.assertEqual(adapter.get_model_pedigree(), "qwen3_5_moe")


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterCreateModelInstance(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的_create_model_instance方法"""

    def test_create_model_instance_when_called_then_delegate_from_pretrained(self):
        """正常：应调用model_cls.from_pretrained并eval"""
        adapter = _make_adapter()
        adapter.config = DummyConfig()
        adapter.model_path = Path(".")
        mock_model = MagicMock()
        mock_model.eval.return_value = mock_model
        mock_cls = MagicMock()
        mock_cls.from_pretrained.return_value = mock_model

        result = adapter._create_model_instance(mock_cls)

        self.assertIs(result, mock_model)
        mock_cls.from_pretrained.assert_called_once()
        mock_model.eval.assert_called_once()


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterHandleDataset(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的handle_dataset方法"""

    def test_handle_dataset_with_image_and_text_when_called_then_return_processed_data(self):
        """正常：图文样本应返回processor处理后的数据"""
        adapter = _make_adapter()
        mock_processor = MagicMock()
        mock_inputs = {"input_ids": torch.tensor([[1, 2]])}
        mock_processor.apply_chat_template.return_value = mock_inputs
        adapter._collect_inputs_to_device = MagicMock(return_value={"input_ids": "ok"})

        with (
            patch(
                "msmodelslim.model.qwen3_5_moe.model_adapter.AutoProcessor.from_pretrained", return_value=mock_processor
            ),
            patch("msmodelslim.model.qwen3_5_moe.model_adapter.get_valid_read_path", side_effect=lambda p, *a, **k: p),
        ):
            result = adapter.handle_dataset([VlmCalibSample(text="describe", image="a.jpg")], device=DeviceType.CPU)

        self.assertEqual(result, [{"input_ids": "ok"}])

    def test_handle_dataset_with_empty_dataset_when_called_then_return_empty_list(self):
        """边界：空数据集应返回空列表"""
        adapter = _make_adapter()

        with patch(
            "msmodelslim.model.qwen3_5_moe.model_adapter.AutoProcessor.from_pretrained", return_value=MagicMock()
        ):
            result = adapter.handle_dataset([], device=DeviceType.CPU)

        self.assertEqual(result, [])

    def test_handle_dataset_with_missing_image_when_called_then_raise_unsupported_error(self):
        """异常：缺少image时应抛出UnsupportedError"""
        adapter = _make_adapter()

        with patch(
            "msmodelslim.model.qwen3_5_moe.model_adapter.AutoProcessor.from_pretrained", return_value=MagicMock()
        ):
            with self.assertRaises(UnsupportedError):
                adapter.handle_dataset([VlmCalibSample(text="hi", image=None)], device=DeviceType.CPU)

    def test_handle_dataset_with_dict_missing_text_when_called_then_raise_unsupported_error(self):
        """异常：dict样本缺少text时应抛出UnsupportedError"""
        adapter = _make_adapter()

        with patch(
            "msmodelslim.model.qwen3_5_moe.model_adapter.AutoProcessor.from_pretrained", return_value=MagicMock()
        ):
            with self.assertRaises(UnsupportedError):
                adapter.handle_dataset([{"image": "a.jpg"}], device=DeviceType.CPU)


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterInitModel(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的init_model方法"""

    def _run_init_model(self, architectures):
        adapter = _make_adapter()
        adapter.config = DummyConfig(architectures=architectures)
        origin_layers = adapter.config.text_config.num_hidden_layers

        mock_model = MagicMock()
        mock_model.eval.return_value = mock_model
        mock_model.config = SimpleNamespace(
            text_config=SimpleNamespace(num_attention_heads=8, num_key_value_heads=4),
            num_attention_heads=None,
            num_key_value_heads=None,
        )

        with (
            patch("msmodelslim.model.qwen3_5_moe.model_adapter.get_valid_read_path", side_effect=lambda p, *a, **k: p),
            patch.object(adapter, "_create_model_instance", return_value=mock_model) as mock_create,
        ):
            model = adapter.init_model(device=DeviceType.CPU)

        return adapter, model, mock_model, mock_create, origin_layers

    def test_init_model_with_moe_architecture_when_called_then_restore_layers(self):
        """正常：MoE架构应加载模型并恢复text_config层数"""
        adapter, model, mock_model, _, origin_layers = self._run_init_model(["Qwen3_5MoeForConditionalGeneration"])

        self.assertIs(model, mock_model)
        self.assertEqual(adapter.config.text_config.num_hidden_layers, origin_layers)
        self.assertEqual(mock_model.config.num_attention_heads, 8)

    def test_init_model_with_dense_architecture_when_called_then_use_dense_class(self):
        """边界：Dense架构应使用Qwen3_5ForConditionalGeneration"""
        adapter, _, _, mock_create, _ = self._run_init_model(["Qwen3_5ForConditionalGeneration"])

        mock_create.assert_called_once()
        self.assertIs(mock_create.call_args[0][0], sys.modules["transformers"].Qwen3_5ForConditionalGeneration)

    def test_init_model_with_invalid_architecture_when_called_then_raise_invalid_model_error(self):
        """异常：未知架构应抛出InvalidModelError"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(architectures=["UnknownArchitecture"])

        with patch("msmodelslim.model.qwen3_5_moe.model_adapter.get_valid_read_path", side_effect=lambda p, *a, **k: p):
            with self.assertRaises(InvalidModelError) as context:
                adapter.init_model(device=DeviceType.CPU)

        self.assertIn("Invalid model architecture", str(context.exception))


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterGenerateModelVisit(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的generate_model_visit方法"""

    def test_generate_model_visit_when_called_then_yield_visual_then_layers(self):
        """正常：应先yield model.visual再yield decoder layers"""
        adapter = _make_adapter()
        adapter.config = DummyConfig()
        mock_visual = MagicMock()
        model = MagicMock()
        model.model = MagicMock()
        model.model.visual = mock_visual

        def mock_generate_decoder_layer(_m):
            yield "model.language_model.layers.0", MagicMock()

        adapter.generate_decoder_layer = MagicMock(side_effect=mock_generate_decoder_layer)

        def mock_visit_func(_m, transformer_blocks=None):
            for name, layer in transformer_blocks:
                yield ProcessRequest(name=name, module=layer, args=(), kwargs={})

        with patch(
            "msmodelslim.model.qwen3_5_moe.model_adapter.generated_decoder_layer_visit_func",
            side_effect=mock_visit_func,
        ):
            requests = list(adapter.generate_model_visit(model))

        self.assertEqual(requests[0].name, "model.visual")
        self.assertIs(requests[0].module, mock_visual)


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterGenerateModelForward(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的generate_model_forward方法"""

    def _make_sample(self):
        sample = {
            "pixel_values": torch.randn(1, 3, 224, 224),
            "image_grid_thw": torch.tensor([[1, 1, 1]]),
            "input_ids": torch.randint(0, 1000, (1, 10)),
            "attention_mask": torch.ones(1, 10),
        }
        sample["input_ids"][0, 0] = 151655
        return sample

    def test_generate_model_forward_with_list_inputs_when_called_then_yield_layers(self):
        """正常：list输入时应先yield visual再yield decoder layers"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=1)
        adapter._has_mtp = MagicMock(return_value=False)

        mock_layer = MagicMock()
        model = MagicMock()
        model.model = MagicMock()
        model.model.visual = MagicMock()
        model.config = SimpleNamespace(image_token_id=151655, text_config=DummyTextConfig())
        model.model.language_model = MagicMock()
        model.model.language_model.embed_tokens = MagicMock(return_value=torch.randn(1, 10, 128))
        model.model.language_model.rotary_emb = MagicMock(return_value=torch.randn(1, 10, 128))
        model.model.get_rope_index = MagicMock(return_value=(torch.arange(10, dtype=torch.long).unsqueeze(0), None))
        adapter.generate_decoder_layer = MagicMock(
            side_effect=lambda _m: iter([("model.language_model.layers.0", mock_layer)])
        )

        gen = adapter.generate_model_forward(model, [self._make_sample()])
        first_req = next(gen)
        self.assertEqual(first_req.name, "model.visual")

        layer_req = gen.send({"pooler_output": torch.randn(1, 10, 128)})
        self.assertEqual(layer_req.name, "model.language_model.layers.0")

        with self.assertRaises(StopIteration):
            gen.send(torch.randn(1, 10, 128))

    def test_generate_model_forward_with_dict_inputs_when_called_then_use_single_sample(self):
        """边界：非list输入时应直接使用单个sample"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=1)
        adapter._has_mtp = MagicMock(return_value=False)

        model = MagicMock()
        model.model = MagicMock()
        model.model.visual = MagicMock()
        model.config = SimpleNamespace(image_token_id=151655, text_config=DummyTextConfig())
        model.model.language_model = MagicMock()
        model.model.language_model.embed_tokens = MagicMock(return_value=torch.randn(1, 10, 128))
        model.model.language_model.rotary_emb = MagicMock(return_value=torch.randn(1, 10, 128))
        model.model.get_rope_index = MagicMock(return_value=(torch.arange(10, dtype=torch.long).unsqueeze(0), None))
        adapter.generate_decoder_layer = MagicMock(
            side_effect=lambda _m: iter([("model.language_model.layers.0", MagicMock())])
        )

        gen = adapter.generate_model_forward(model, self._make_sample())
        self.assertEqual(next(gen).name, "model.visual")


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterGenerateDecoderLayer(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的generate_decoder_layer方法"""

    def test_generate_decoder_layer_when_called_then_yield_language_model_layers(self):
        """正常：应按层索引yield language_model层"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=2)
        adapter._load_decoder_if_not_exist = MagicMock(side_effect=lambda _m, _n, i: f"layer-{i}")
        adapter._has_mtp = MagicMock(return_value=False)

        items = list(adapter.generate_decoder_layer(MagicMock()))

        self.assertEqual(len(items), 2)
        self.assertEqual(items[0][0], "model.language_model.layers.0")

    def test_generate_decoder_layer_with_mtp_when_called_then_yield_mtp_layer(self):
        """边界：含MTP权重时应额外yield mtp层"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=1)
        adapter._load_decoder_if_not_exist = MagicMock(return_value=MagicMock())
        adapter._has_mtp = MagicMock(return_value=True)
        adapter._load_mtp_if_not_loaded = MagicMock(return_value=MagicMock(name="mtp-layer"))

        items = list(adapter.generate_decoder_layer(MagicMock()))

        self.assertEqual(items[-1][0], "mtp")


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterEnableKvCache(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的enable_kv_cache方法"""

    def test_enable_kv_cache_with_true_when_called_then_enable_cache(self):
        """正常：need_kv_cache为True时应启用缓存"""
        adapter = _make_adapter()
        model = SimpleNamespace(config=SimpleNamespace(use_cache=None))

        adapter.enable_kv_cache(model, True)

        self.assertTrue(model.config.use_cache)

    def test_enable_kv_cache_with_false_when_called_then_disable_cache(self):
        """边界：need_kv_cache为False时应禁用缓存"""
        adapter = _make_adapter()
        model = SimpleNamespace(config=SimpleNamespace(use_cache=True))

        adapter.enable_kv_cache(model, False)

        self.assertFalse(model.config.use_cache)


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterGetAdapterConfigForSubgraph(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的get_adapter_config_for_subgraph方法"""

    def test_get_adapter_config_for_subgraph_when_called_then_return_norm_linear_configs(self):
        """正常：应按full_attention_interval返回norm-linear配置"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=6, full_attention_interval=2)

        result = adapter.get_adapter_config_for_subgraph()

        self.assertEqual(len(result), 3)
        self.assertIsInstance(result[0], AdapterConfig)
        self.assertEqual(result[0].subgraph_type, "norm-linear")
        self.assertEqual(
            result[0].mapping.source,
            "model.language_model.layers.1.input_layernorm",
        )

    def test_get_adapter_config_for_subgraph_with_zero_layers_when_called_then_return_empty_list(self):
        """边界：无可匹配层时应返回空列表"""
        adapter = _make_adapter()
        adapter.config = DummyConfig(num_hidden_layers=0, full_attention_interval=2)

        result = adapter.get_adapter_config_for_subgraph()

        self.assertEqual(result, [])


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterGetWeightMap(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的_get_weight_map方法"""

    def test_get_weight_map_when_called_then_return_weight_map(self):
        """正常：应从index.json加载weight_map"""
        adapter = _make_adapter()
        index_data = {"weight_map": {"mtp.fc.weight": "model.safetensors"}}

        with tempfile.TemporaryDirectory() as tmpdir:
            adapter.model_path = tmpdir
            with patch("msmodelslim.model.qwen3_5_moe.model_adapter.json_safe_load", return_value=index_data):
                adapter._get_weight_map.cache_clear()
                result = adapter._get_weight_map()

        self.assertEqual(result["mtp.fc.weight"], "model.safetensors")


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterHasMtp(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的_has_mtp方法"""

    def test_has_mtp_with_mtp_keys_when_called_then_return_true(self):
        """正常：weight_map含mtp键时应返回True"""
        adapter = _make_adapter()

        with patch.object(adapter, "_get_weight_map", return_value={"mtp.fc.weight": "f.safetensors"}):
            self.assertTrue(adapter._has_mtp())

    def test_has_mtp_without_mtp_keys_when_called_then_return_false(self):
        """边界：无mtp键时应返回False"""
        adapter = _make_adapter()

        with patch.object(adapter, "_get_weight_map", return_value={"model.weight": "f.safetensors"}):
            self.assertFalse(adapter._has_mtp())


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterLoadDecoderIfNotExist(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的_load_decoder_if_not_exist方法"""

    def test_load_decoder_if_not_exist_when_layer_loaded_then_return_existing(self):
        """正常：层已加载时应直接返回"""
        adapter = _make_adapter()
        existing = MagicMock()
        existing.input_layernorm.weight.device = torch.device("cpu")
        existing.mlp = MagicMock()
        existing.mlp.experts = MagicMock()

        model = MagicMock()
        model.get_submodule = MagicMock(return_value=existing)

        result = adapter._load_decoder_if_not_exist(model, "model.language_model.layers.0", 0)

        self.assertIs(result, existing)

    def test_load_decoder_if_not_exist_when_layer_missing_then_create_and_append(self):
        """异常：层不存在时应创建并追加到module_list"""
        adapter = _make_adapter()
        adapter.config = DummyConfig()

        mock_decoder = MagicMock()
        mock_decoder.eval.return_value = mock_decoder
        mock_decoder.mlp = MagicMock()

        class TemplateMeta(type):
            def __call__(cls, config, layer_idx):
                return mock_decoder

        class TemplateLayer(metaclass=TemplateMeta):
            pass

        module_list = [TemplateLayer()]
        model = MagicMock()
        model.get_submodule = MagicMock(side_effect=AttributeError("missing"))
        model.model = MagicMock()
        model.model.language_model = MagicMock()
        model.model.language_model.layers = module_list

        with patch.object(adapter, "_get_state_dict", return_value={}):
            result = adapter._load_decoder_if_not_exist(model, "model.language_model.layers.1", 1)

        self.assertIs(result, mock_decoder)
        self.assertIn(mock_decoder, module_list)


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterGetStateDict(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的_get_state_dict方法"""

    def test_get_state_dict_with_valid_weights_when_called_then_load_tensors(self):
        """正常：应从safetensors加载权重"""
        adapter = _make_adapter()
        adapter.model_path = "."
        linear = torch.nn.Linear(4, 8)
        weight_map = {"weight": "model.safetensors", "bias": "model.safetensors"}

        with patch.object(adapter, "_get_weight_map", return_value=weight_map):
            with patch("msmodelslim.model.qwen3_5_moe.model_adapter.safe_open") as mock_safe_open:
                mock_f = MagicMock()
                mock_f.get_tensor = lambda name: torch.randn(8, 4) if name == "weight" else torch.randn(8)
                mock_safe_open.return_value.__enter__ = MagicMock(return_value=mock_f)
                mock_safe_open.return_value.__exit__ = MagicMock(return_value=False)
                with patch(
                    "msmodelslim.model.qwen3_5_moe.model_adapter.get_valid_read_path", side_effect=lambda p, *a, **k: p
                ):
                    result = adapter._get_state_dict(linear, prefix="")

        self.assertIn("weight", result)
        self.assertIn("bias", result)

    def test_get_state_dict_with_param_not_in_weight_map_when_called_then_skip_param(self):
        """边界：weight_map中不存在的参数应被跳过"""
        adapter = _make_adapter()
        linear = torch.nn.Linear(4, 8)

        with patch.object(adapter, "_get_weight_map", return_value={}):
            result = adapter._get_state_dict(linear, prefix="")

        self.assertEqual(result, {})


@unittest.skipUnless(_QWEN35_MOE_IMPORT_OK, "Qwen3.5-MoE dependencies are not available for import")
class TestQwen3_5ModelAdapterLoadMtpIfNotLoaded(unittest.TestCase):
    """测试Qwen3_5ModelAdapter的_load_mtp_if_not_loaded方法"""

    def test_load_mtp_if_not_loaded_when_cached_then_return_existing(self):
        """正常：MTP已挂载时应直接返回"""
        adapter = _make_adapter()
        model = MagicMock()
        model.mtp = MagicMock(name="cached-mtp")

        result = adapter._load_mtp_if_not_loaded(model)

        self.assertIs(result, model.mtp)

    def test_load_mtp_if_not_loaded_when_missing_then_load_and_mount(self):
        """边界：MTP未加载时应挂载到model.mtp"""
        adapter = _make_adapter()
        model = MagicMock(spec=[])
        mock_predictor = MagicMock()

        with patch.object(adapter, "_load_mtp_predictor", return_value=mock_predictor):
            result = adapter._load_mtp_if_not_loaded(model)

        model.set_submodule.assert_called_once_with("mtp", mock_predictor)
        self.assertIs(result, model.mtp)
