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

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import torch  # noqa: F401
except ModuleNotFoundError as e:
    # Importing msmodelslim triggers torch usage in logging utilities.
    raise unittest.SkipTest("torch is not installed; skip qwen2_5_vl adapter unit tests") from e

from msmodelslim.core.const import DeviceType
from msmodelslim.infra.vlm_dataset_loader import VlmCalibSample
from msmodelslim.utils.exception import UnsupportedError


try:
    from msmodelslim.model.qwen2_5_vl.model_adapter import Qwen25VLModelAdapter
    _QWEN25_VL_IMPORT_OK = True
except Exception:
    # If transformers does not provide qwen2_5_vl modeling, importing adapter may fail.
    Qwen25VLModelAdapter = None
    _QWEN25_VL_IMPORT_OK = False


class DummyVisionConfig:
    def __init__(self, depth: int = 2):
        self.depth = depth


class DummyConfig:
    """Minimal config stub for Qwen25VLModelAdapter UT."""

    def __init__(self, num_hidden_layers: int = 3, output_attentions: bool = False, vision_depth: int = 2):
        self.num_hidden_layers = num_hidden_layers
        self.output_attentions = output_attentions
        self.vision_config = DummyVisionConfig(depth=vision_depth)
        self.use_cache = True


@unittest.skipUnless(_QWEN25_VL_IMPORT_OK, "Qwen2.5-VL dependencies are not available for import")
class TestQwen25VLModelAdapter(unittest.TestCase):
    def setUp(self):
        self.model_type = "Qwen2.5-VL-7B-Instruct"
        self.model_path = Path(".")

    def test_get_model_type(self):
        with patch("msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained", return_value=DummyConfig()):
            adapter = Qwen25VLModelAdapter(self.model_type, self.model_path, trust_remote_code=False)
            adapter.model_type = self.model_type
            self.assertEqual(adapter.get_model_type(), self.model_type)

    def test_get_model_pedigree(self):
        with patch("msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained", return_value=DummyConfig()):
            adapter = Qwen25VLModelAdapter(self.model_type, self.model_path, trust_remote_code=False)
            self.assertEqual(adapter.get_model_pedigree(), "qwen25_vl")

    def test_enable_kv_cache(self):
        with patch("msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained", return_value=DummyConfig()):
            adapter = Qwen25VLModelAdapter(self.model_type, self.model_path, trust_remote_code=False)
            model = SimpleNamespace(config=SimpleNamespace(use_cache=None))
            adapter.enable_kv_cache(model, True)
            self.assertTrue(model.config.use_cache)
            adapter.enable_kv_cache(model, False)
            self.assertFalse(model.config.use_cache)

    def test_generate_decoder_layer_yields_expected_names(self):
        with patch("msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained", return_value=DummyConfig()):
            adapter = Qwen25VLModelAdapter(self.model_type, self.model_path, trust_remote_code=False)
            adapter.config = DummyConfig(num_hidden_layers=3)

            dummy_model = MagicMock()
            adapter._load_decoder_if_not_exist = MagicMock(side_effect=lambda _m, _n, _i: f"layer-{_i}")

            items = list(adapter.generate_decoder_layer(dummy_model))
            self.assertEqual(items, [("model.layers.0", "layer-0"), ("model.layers.1", "layer-1"), ("model.layers.2", "layer-2")])

            adapter._load_decoder_if_not_exist.assert_any_call(dummy_model, "model.layers.0", 0)
            adapter._load_decoder_if_not_exist.assert_any_call(dummy_model, "model.layers.1", 1)
            adapter._load_decoder_if_not_exist.assert_any_call(dummy_model, "model.layers.2", 2)
            self.assertEqual(adapter._load_decoder_if_not_exist.call_count, 3)

    def test_handle_dataset_requires_image_and_text(self):
        with patch("msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained", return_value=DummyConfig()):
            adapter = Qwen25VLModelAdapter(self.model_type, self.model_path, trust_remote_code=False)

            # AutoProcessor.from_pretrained must be mocked to avoid resolving a real model
            # from `model_path` on environments with full transformers installed.
            with patch(
                "msmodelslim.model.qwen2_5_vl.model_adapter.AutoProcessor.from_pretrained",
                return_value=MagicMock(),
            ):
                with self.assertRaises(UnsupportedError):
                    adapter.handle_dataset([VlmCalibSample(text="hi", image=None)], device=DeviceType.CPU)

                with self.assertRaises(UnsupportedError):
                    adapter.handle_dataset([VlmCalibSample(text=None, image="a.jpg")], device=DeviceType.CPU)

    def test_handle_dataset_happy_path(self):
        with patch("msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained", return_value=DummyConfig()):
            adapter = Qwen25VLModelAdapter(self.model_type, self.model_path, trust_remote_code=False)

            dataset = [VlmCalibSample(text="describe", image="a.jpg")]

            mock_processor = MagicMock()
            mock_processor.apply_chat_template.return_value = "TEMPLATE_TEXT"
            mock_inputs = MagicMock()
            mock_processor.return_value = mock_inputs

            # Make _collect_inputs_to_device deterministic
            adapter._collect_inputs_to_device = MagicMock(return_value={"input_ids": "ok"})

            with (
                patch("msmodelslim.model.qwen2_5_vl.model_adapter.AutoProcessor.from_pretrained", return_value=mock_processor) as p_proc,
                patch("msmodelslim.model.qwen2_5_vl.model_adapter.process_vision_info", return_value=(["img"], None)) as p_vis,
                patch("msmodelslim.model.qwen2_5_vl.model_adapter.get_valid_read_path", side_effect=lambda p, *a, **k: p) as p_path,
            ):
                out = adapter.handle_dataset(dataset, device=DeviceType.CPU)

            self.assertEqual(out, [{"input_ids": "ok"}])
            p_proc.assert_called_once()
            p_vis.assert_called_once()
            p_path.assert_called()
            mock_processor.apply_chat_template.assert_called_once()
            mock_processor.assert_called_once()

            # Ensure we request expected keys for device collection
            args, kwargs = adapter._collect_inputs_to_device.call_args
            self.assertIs(args[0], mock_inputs)
            self.assertEqual(args[1], DeviceType.CPU)
            self.assertIn("keys", kwargs)
            self.assertIn("defaults", kwargs)
            self.assertIn("input_ids", kwargs["keys"])
            self.assertIn("pixel_values", kwargs["keys"])
            self.assertEqual(kwargs["defaults"].get("logits_to_keep"), 0)

    def test_init_model_calls_from_pretrained_and_restores_num_layers(self):
        with patch("msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained", return_value=DummyConfig()):
            adapter = Qwen25VLModelAdapter(self.model_type, self.model_path, trust_remote_code=False)
            adapter.config = DummyConfig(num_hidden_layers=5, vision_depth=2)

            origin_layers = adapter.config.num_hidden_layers

            mock_model = MagicMock()
            mock_model.eval.return_value = mock_model

            with (
                patch("msmodelslim.model.qwen2_5_vl.model_adapter.get_valid_read_path", side_effect=lambda p, *a, **k: p),
                patch("transformers.Qwen2_5_VLForConditionalGeneration") as mock_cls,
                patch.object(adapter, "_get_state_dict", return_value={}),
            ):
                mock_cls.from_pretrained.return_value = mock_model
                model = adapter.init_model(device=DeviceType.CPU)

            self.assertIs(model, mock_model)
            # restored
            self.assertEqual(adapter.config.num_hidden_layers, origin_layers)
            self.assertEqual(getattr(adapter.config, "_attn_implementation", None), "eager")
            mock_model.load_state_dict.assert_called_once()

            # called with key kwargs
            _, call_kwargs = mock_cls.from_pretrained.call_args
            self.assertEqual(call_kwargs.get("config"), adapter.config)
            self.assertEqual(call_kwargs.get("local_files_only"), True)
            self.assertEqual(call_kwargs.get("device_map"), "cpu")
            self.assertEqual(call_kwargs.get("attn_implementation"), "eager")