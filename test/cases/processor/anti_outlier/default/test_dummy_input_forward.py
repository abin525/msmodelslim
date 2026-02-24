#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Unit tests for msmodelslim.processor.anti_outlier.default.dummy_input_forward.
Covers: is_multimodal_model, get_language_model_from_vl, llm_dummy_forward.
"""
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from msmodelslim.processor.anti_outlier.default.dummy_input_forward import (
    is_multimodal_model,
    get_language_model_from_vl,
    llm_dummy_forward,
)


class TestIsMultimodalModel(unittest.TestCase):
    """Tests for is_multimodal_model."""

    def test_returns_false_when_no_vision_config_and_no_language_model(self):
        model = MagicMock()
        model.config = MagicMock()
        del model.config.vision_config
        del model.language_model
        model.config.model_type = "llama"
        model.config.architectures = ["LlamaForCausalLM"]
        self.assertFalse(is_multimodal_model(model))

    def test_returns_true_when_has_vision_config(self):
        model = MagicMock()
        model.config = MagicMock()
        model.config.vision_config = MagicMock()
        model.config.architectures = []
        self.assertTrue(is_multimodal_model(model))

    def test_returns_true_when_has_language_model_attribute(self):
        model = MagicMock()
        model.config = MagicMock()
        model.config.vision_config = None
        model.language_model = MagicMock()
        self.assertTrue(is_multimodal_model(model))

    def test_returns_true_when_model_type_phi4mm(self):
        model = MagicMock()
        model.config = MagicMock()
        model.config.model_type = "phi4mm"
        model.config.architectures = []
        self.assertTrue(is_multimodal_model(model))

    def test_returns_true_when_has_vision_lora(self):
        model = MagicMock()
        model.config = MagicMock()
        model.config.vision_lora = MagicMock()
        model.config.architectures = []
        self.assertTrue(is_multimodal_model(model))

    def test_returns_true_when_has_audio_processor(self):
        model = MagicMock()
        model.config = MagicMock()
        model.config.audio_processor = MagicMock()
        model.config.architectures = []
        self.assertTrue(is_multimodal_model(model))

    def test_returns_true_when_has_embd_layer_with_image_embd_layer(self):
        model = MagicMock()
        model.config = MagicMock()
        model.config.embd_layer = MagicMock()
        model.config.embd_layer.image_embd_layer = MagicMock()
        model.config.architectures = []
        self.assertTrue(is_multimodal_model(model))

    def test_returns_true_when_nemotron_parse_architecture(self):
        model = MagicMock()
        model.config = MagicMock()
        model.config.architectures = ["NemotronParseForConditionalGeneration"]
        self.assertTrue(is_multimodal_model(model))

    def test_returns_false_when_architectures_do_not_contain_nemotronparse(self):
        model = MagicMock()
        model.config = MagicMock()
        model.config.architectures = ["T5ForConditionalGeneration"]
        self.assertFalse(is_multimodal_model(model))


class TestGetLanguageModelFromVl(unittest.TestCase):
    """Tests for get_language_model_from_vl."""

    def test_returns_model_model_language_model_lineage_when_present(self):
        lm = MagicMock(spec=nn.Module)
        parent = MagicMock()
        parent.language_model = lm
        model = MagicMock()
        model.model = parent
        result = get_language_model_from_vl(model)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 3)
        self.assertIs(result[0], model)
        self.assertIs(result[1], parent)
        self.assertIs(result[2], lm)

    def test_returns_model_language_model_lineage_when_no_model_model(self):
        lm = MagicMock(spec=nn.Module)
        model = MagicMock()
        model.model = None
        model.language_model = lm
        result = get_language_model_from_vl(model)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 2)
        self.assertIs(result[1], lm)

    def test_returns_none_when_no_language_model_and_not_multimodal(self):
        model = MagicMock()
        model.model = None
        model.language_model = None
        model.decoder = MagicMock()
        model.config = MagicMock()
        model.config.vision_config = None
        model.config.architectures = []
        result = get_language_model_from_vl(model)
        self.assertIsNone(result)

    def test_returns_decoder_lineage_when_multimodal_with_decoder(self):
        decoder = MagicMock(spec=nn.Module)
        model = MagicMock()
        model.model = None
        model.language_model = None
        model.decoder = decoder
        model.config = MagicMock()
        model.config.vision_config = MagicMock()
        result = get_language_model_from_vl(model)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 2)
        self.assertIs(result[1], decoder)


class _CausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(is_encoder_decoder=False)

    def forward(self, input_ids, **kwargs):
        return self.linear(input_ids.float())


class _EncoderDecoderLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.device = torch.device("cpu")
        self.config = type("_E", (), {"is_encoder_decoder": True})()

    def forward(self, input_ids, decoder_input_ids=None, **kwargs):
        return self.linear(input_ids.float())


class TestLlmDummyForward(unittest.TestCase):
    """Tests for llm_dummy_forward."""

    def test_calls_model_with_fake_input_for_causal_lm(self):
        model = _CausalLM()
        llm_dummy_forward(model)
        self.assertTrue(hasattr(model, "linear"))

    def test_calls_model_with_encoder_decoder_input_ids_when_encoder_decoder(self):
        model = _EncoderDecoderLM()
        llm_dummy_forward(model)
        self.assertTrue(hasattr(model, "linear"))

    @patch("msmodelslim.processor.anti_outlier.default.dummy_input_forward.is_multimodal_model")
    def test_nemotron_vl_runs_language_model_only(self, mock_is_multimodal):
        mock_is_multimodal.return_value = True
        lm = MagicMock(spec=nn.Module)
        model = MagicMock(spec=nn.Module)
        model.device = torch.device("cpu")
        model.config = MagicMock()
        type(model).__name__ = "nemotronparse"
        with patch(
            "msmodelslim.processor.anti_outlier.default.dummy_input_forward.get_language_model_from_vl",
            return_value=[model, lm],
        ):
            with patch.object(lm, "__call__", return_value=None):
                llm_dummy_forward(model)
        lm.assert_called_once()
        call_kw = lm.call_args[1]
        self.assertFalse(call_kw.get("use_cache", True))

    @patch("msmodelslim.processor.anti_outlier.default.dummy_input_forward.is_multimodal_model")
    def test_nemotron_vl_raises_when_language_model_extraction_fails(self, mock_is_multimodal):
        mock_is_multimodal.return_value = True
        model = MagicMock(spec=nn.Module)
        model.device = torch.device("cpu")
        model.config = MagicMock()
        type(model).__name__ = "nemotronparse"
        with patch(
            "msmodelslim.processor.anti_outlier.default.dummy_input_forward.get_language_model_from_vl",
            return_value=None,
        ):
            with self.assertRaises(ValueError) as ctx:
                llm_dummy_forward(model)
        self.assertIn("Cannot extract language_model", str(ctx.exception))
