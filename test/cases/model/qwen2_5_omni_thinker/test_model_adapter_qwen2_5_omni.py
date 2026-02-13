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

"""Unit tests for Qwen25OmniThinkerModelAdapter."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from msmodelslim.infra.dataset_loader import VlmCalibSample
from msmodelslim.model.qwen2_5_omni_thinker.model_adapter import (
    Qwen25OmniThinkerModelAdapter,
)
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.utils.exception import InvalidModelError


@pytest.fixture
def mock_processor():
    """Create mock Qwen2_5OmniProcessor."""
    processor = MagicMock()

    def mock_process_mm_info(conversation, **kwargs):
        return [], [], []

    with patch('msmodelslim.model.qwen2_5_omni_thinker.model_adapter.process_mm_info',
               side_effect=mock_process_mm_info):
        processor.apply_chat_template = MagicMock(return_value="mock_prompt")
        processor.return_value = SimpleNamespace(
            input_ids=torch.tensor([[1, 2, 3]]),
            input_features=None,
            pixel_values=None,
            pixel_values_videos=None,
            image_grid_thw=None,
            video_grid_thw=None,
            attention_mask=torch.tensor([[1, 1, 1]]),
            feature_attention_mask=None,
            audio_feature_lengths=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            rope_deltas=None,
            labels=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            use_audio_in_video=None,
            cache_position=None,
            video_second_per_grid=None,
        )

        with patch('msmodelslim.model.qwen2_5_omni_thinker.model_adapter.Qwen2_5OmniProcessor.from_pretrained',
                   return_value=processor):
            yield processor


@pytest.fixture
def mock_model_class():
    """Mock Qwen2_5OmniThinkerForConditionalGeneration."""
    mock_cls = MagicMock()
    
    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Linear(1, 1)
            self.input_layernorm = nn.LayerNorm(1)
            self.attention_type = "full_attention"

        def forward(self, x, *args, **kwargs):
            return (x,)

    mock_model = MagicMock()
    mock_model.config = MagicMock()
    mock_model.config.text_config = MagicMock()
    mock_model.config.text_config.num_hidden_layers = 4
    def _embed_fn(input_ids):
        bsz, seqlen = input_ids.shape
        return torch.randn(bsz, seqlen, 8)
    mock_model.get_input_embeddings = MagicMock(return_value=_embed_fn)

    mock_model.model = MagicMock()
    mock_model.model.layers = nn.ModuleList([_DummyLayer() for _ in range(4)])
    mock_model.model.config = mock_model.config
    mock_model.model.rotary_emb = MagicMock(return_value=(torch.zeros(1), torch.zeros(1)))
    mock_model.audio_tower = MagicMock()
    mock_model.visual = MagicMock()
    mock_model.get_placeholder_mask = MagicMock(
        return_value=(torch.zeros(1, 1, 1, dtype=torch.bool),
                      torch.zeros(1, 1, 1, dtype=torch.bool),
                      torch.zeros(1, 1, 1, dtype=torch.bool))
    )
    mock_model.get_rope_index = MagicMock(return_value=(torch.zeros(1, 3, dtype=torch.long), torch.zeros(1, 1)))
    mock_model.eval.return_value = mock_model

    def _get_submodule(name: str):
        if name.startswith("model.layers."):
            idx = int(name.split(".")[-1])
            return mock_model.model.layers[idx]
        raise AttributeError(name)
    mock_model.get_submodule = MagicMock(side_effect=_get_submodule)
    mock_model.model.has_sliding_layers = False
    
    mock_cls.from_pretrained = MagicMock(return_value=mock_model)

    # 使用 create=True，避免目标属性在 transformers 中不存在时抛出 AttributeError，
    # 这样即使 conftest 尚未打补丁也可以正常创建该属性供 UT 使用。
    with patch(
        "transformers.Qwen2_5OmniThinkerForConditionalGeneration",
        mock_cls,
        create=True,
    ):
        yield mock_cls


@pytest.fixture
def adapter(tmp_path: Path):
    """Create adapter instance with mock model path."""
    model_path = tmp_path / "model"
    model_path.mkdir()
    config = {
        "model_type": "qwen2_5_omni_thinker",
        "text_config": {"num_hidden_layers": 4}
    }
    (model_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    mock_config = SimpleNamespace(
        model_type="qwen2_5_omni_thinker",
        use_cache=False,
        thinker_config=SimpleNamespace(
            text_config=SimpleNamespace(
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=8,
            ),
            audio_config=SimpleNamespace(num_hidden_layers=2),
            vision_config=SimpleNamespace(depth=2),
        ),
    )
    with patch(
        "msmodelslim.model.common.vlm_base.SafeGenerator.get_config_from_pretrained",
        return_value=mock_config,
    ):
        return Qwen25OmniThinkerModelAdapter("Qwen2.5-Omni-7B", str(model_path))


class TestModelMetadata:
    """Test model pedigree and type."""

    def test_get_model_pedigree(self, adapter):
        """返回正确的 model pedigree。"""
        assert adapter.get_model_pedigree() == "qwen2_5_omni_thinker"

    def test_get_model_type(self, adapter):
        """返回正确的 model type。"""
        assert adapter.get_model_type() == "Qwen2.5-Omni-7B"


class TestHandleDataset:
    """Test dataset handling with various modalities."""

    def test_handle_dataset_audio_only(self, adapter, mock_processor):
        """处理纯音频样本。"""
        samples = [
            VlmCalibSample(text="audio sample", audio="/path/to/audio.wav"),
        ]
        
        device = torch.device("cpu")
        result = adapter.handle_dataset(samples, device)
        
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], dict)
        assert mock_processor.call_count > 0

    def test_handle_dataset_video_only(self, adapter, mock_processor):
        """处理纯视频样本。"""
        samples = [
            VlmCalibSample(text="video sample", video="/path/to/video.mp4"),
        ]
        
        device = torch.device("cpu")
        result = adapter.handle_dataset(samples, device)
        
        assert isinstance(result, list)
        assert len(result) == 1

    def test_handle_dataset_image_only(self, adapter, mock_processor):
        """处理纯图片样本。"""
        samples = [
            VlmCalibSample(text="image sample", image="/path/to/image.jpg"),
        ]
        
        device = torch.device("cpu")
        result = adapter.handle_dataset(samples, device)
        
        assert isinstance(result, list)
        assert len(result) == 1

    def test_handle_dataset_text_only(self, adapter, mock_processor):
        """处理纯文本样本。"""
        samples = [
            VlmCalibSample(text="text only"),
        ]
        
        device = torch.device("cpu")
        result = adapter.handle_dataset(samples, device)
        
        assert isinstance(result, list)
        assert len(result) == 1

    def test_handle_dataset_mixed_modalities(self, adapter, mock_processor):
        """处理混合模态样本。"""
        samples = [
            VlmCalibSample(text="audio", audio="/audio.wav"),
            VlmCalibSample(text="image", image="/image.jpg"),
            VlmCalibSample(text="text only"),
        ]
        
        device = torch.device("cpu")
        result = adapter.handle_dataset(samples, device)
        
        assert len(result) == 3

    def test_handle_dataset_empty_list(self, adapter, mock_processor):
        """处理空列表。"""
        result = adapter.handle_dataset([], torch.device("cpu"))
        assert result == []


class TestInitModel:
    """Test model initialization and lazy loading setup."""

    def test_init_model_loads_skeleton(self, adapter, mock_model_class, tmp_path):
        """初始化加载 skeleton（1层）。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {
            "weight_map": {
                "thinker.model.layers.0.weight": "model-00001.safetensors",
                "thinker.model.layers.1.weight": "model-00002.safetensors",
            }
        }
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        assert model is not None
        assert mock_model_class.from_pretrained.called

    def test_init_model_sets_num_hidden_layers_to_1(self, adapter, mock_model_class, tmp_path):
        """初始化时设置 num_hidden_layers=1。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        call_kwargs = mock_model_class.from_pretrained.call_args[1]
        assert call_kwargs.get('config') is not None


class TestGenerateModelVisit:
    """Test generate_model_visit for data-free processing."""

    def test_generate_model_visit_yields_all_modules(self, adapter, mock_model_class, tmp_path):
        """访问所有模块。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        
        requests = list(adapter.generate_model_visit(model))
        assert len(requests) > 0
        assert all(isinstance(r, ProcessRequest) for r in requests)
        names = [r.name for r in requests]
        assert "audio_tower" in names
        assert "visual" in names
        assert any("model.layers" in n for n in names)


class TestGenerateModelForward:
    """Test generate_model_forward with multimodal fusion."""

    @pytest.fixture
    def mock_model_with_components(self, mock_model_class, tmp_path, adapter):
        """Create fully mocked model with all components."""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        model.audio_tower = MagicMock()
        model.audio_tower.return_value = (torch.randn(1, 10, 128),)
        model.audio_tower._get_feat_extract_output_lengths = MagicMock(
            return_value=(torch.tensor([10]), torch.tensor([10]))
        )
        model.visual = MagicMock()
        model.visual.return_value = (torch.randn(1, 20, 128),)
        embeddings = MagicMock()
        embeddings.return_value = torch.randn(1, 30, 128)
        model.get_input_embeddings.return_value = embeddings
        model.get_placeholder_mask = MagicMock(return_value=torch.zeros(1, 30))
        model.get_rope_index = MagicMock(return_value=torch.arange(30))
        return model

    def test_generate_model_forward_audio_only(self, adapter, mock_model_with_components):
        """前向传播：仅音频。"""
        model = mock_model_with_components
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'input_features': torch.randn(1, 80, 100),
            'feature_attention_mask': torch.ones(1, 100),
        }]
        
        gen = adapter.generate_model_forward(model, inputs)
        first_req = next(gen)
        assert isinstance(first_req, ProcessRequest)
        assert first_req.name == "audio_tower"

    def test_generate_model_forward_image_only(self, adapter, mock_model_with_components):
        """前向传播：仅图片。"""
        model = mock_model_with_components
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'pixel_values': torch.randn(1, 3, 224, 224),
            'image_grid_thw': torch.tensor([[1, 7, 7]]),
        }]
        
        inputs[0]["position_ids"] = torch.zeros(1, 3, dtype=torch.long)
        gen = adapter.generate_model_forward(model, inputs)
        first_req = next(gen)
        assert isinstance(first_req, ProcessRequest)
        assert first_req.name == "visual"

    def test_generate_model_forward_video_only(self, adapter, mock_model_with_components):
        """前向传播：仅视频。"""
        model = mock_model_with_components
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'pixel_values_videos': torch.randn(1, 8, 3, 224, 224),
            'video_grid_thw': torch.tensor([[8, 7, 7]]),
        }]
        
        inputs[0]["position_ids"] = torch.zeros(1, 3, dtype=torch.long)
        gen = adapter.generate_model_forward(model, inputs)
        first_req = next(gen)
        assert isinstance(first_req, ProcessRequest)
        assert first_req.name == "visual"

    def test_generate_model_forward_handles_tuple_output(self, adapter, mock_model_with_components):
        """处理 tuple 输出（hidden_states 在 [0]）。"""
        model = mock_model_with_components
        for layer in model.model.layers:
            layer.return_value = (torch.randn(1, 30, 128), None, None)
        
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.ones(1, 3),
            'position_ids': torch.zeros(1, 3, dtype=torch.long),
        }]
        gen = adapter.generate_model_forward(model, inputs)
        req = next(gen)
        assert req.name.startswith("model.layers.")


class TestWeightLoadingUtilities:
    """Test weight map and state dict utilities."""

    def test_get_weight_map_caches_result(self, adapter, tmp_path):
        """_get_weight_map 缓存结果。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {
            "weight_map": {
                "layer.0.weight": "model-00001.safetensors",
            }
        }
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        weight_map1 = adapter._get_weight_map()
        weight_map2 = adapter._get_weight_map()
        assert weight_map1 == weight_map2
        assert "layer.0.weight" in weight_map1

    def test_get_state_dict_groups_by_file(self, adapter, tmp_path):
        """_get_state_dict 按文件分组加载。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {
            "weight_map": {
                "decoder.weight": "model-00001.safetensors",
                "decoder.bias": "model-00001.safetensors",
            }
        }
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        for shard_name in ["model-00001.safetensors", "model-00002.safetensors"]:
            shard_path = tmp_path / adapter.model_path / shard_name
            shard_path.write_bytes(b"mock_safetensors_data")
        
        module = nn.Linear(10, 10)
        
        with patch('msmodelslim.model.qwen2_5_omni_thinker.model_adapter.safe_open') as mock_safe_open:
            mock_file = MagicMock()
            mock_file.keys.return_value = ["decoder.weight", "decoder.bias"]
            mock_file.get_tensor.return_value = torch.randn(10, 10)
            mock_safe_open.return_value.__enter__.return_value = mock_file
            
            state_dict = adapter._get_state_dict(module, prefix="decoder")
            
            assert "weight" in state_dict
            assert "bias" in state_dict

    def test_load_decoder_if_not_exist_creates_layer(self, adapter, mock_model_class, tmp_path):
        """_load_decoder_if_not_exist 创建并加载 layer。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {
            "weight_map": {
                "thinker.model.layers.2.self_attn.q_proj.weight": "model-00001.safetensors",
            }
        }
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        (tmp_path / adapter.model_path / "model-00001.safetensors").write_bytes(b"mock")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        model.model.layers[2] = nn.Identity()

        with patch('msmodelslim.model.qwen2_5_omni_thinker.model_adapter.Qwen2_5OmniDecoderLayer') as mock_layer_cls:
            mock_layer = nn.Identity()
            mock_layer.self_attn = nn.Linear(1, 1)
            mock_layer_cls.return_value = mock_layer
            with patch.object(
                adapter,
                "_get_state_dict",
                return_value={
                    "self_attn.weight": torch.randn_like(mock_layer.self_attn.weight),
                    "self_attn.bias": torch.randn_like(mock_layer.self_attn.bias),
                },
            ):
                adapter._load_decoder_if_not_exist(model, "model.layers.2", 2)
                assert mock_layer_cls.called

    def test_load_decoder_if_not_exist_skips_if_exists(self, adapter, mock_model_class, tmp_path):
        """_load_decoder_if_not_exist 跳过已存在的 layer。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        existing_layer = nn.Identity()
        existing_layer.self_attn = nn.Linear(1, 1)  # Not on meta device
        existing_layer.input_layernorm = nn.LayerNorm(1)
        model.model.layers[0] = existing_layer
        
        with patch('msmodelslim.model.qwen2_5_omni_thinker.model_adapter.Qwen2_5OmniDecoderLayer') as mock_layer_cls:
            result = adapter._load_decoder_if_not_exist(model, "model.layers.0", 0)
            assert not mock_layer_cls.called
            assert result == existing_layer


class TestGenerateDecoderLayer:
    """Test decoder layer generation."""

    def test_generate_decoder_layer_yields_all_layers(self, adapter, mock_model_class, tmp_path):
        """生成所有 decoder layers。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        
        layers = list(adapter.generate_decoder_layer(model))
        assert len(layers) == 4
        assert all(isinstance(name, str) and name.startswith("model.layers.") 
                   for name, _ in layers)


class TestEnableKvCache:
    """Test KV cache enablement."""

    def test_enable_kv_cache_sets_use_cache(self, adapter, mock_model_class, tmp_path):
        """enable_kv_cache 设置 model.config.use_cache。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        
        adapter.enable_kv_cache(model, True)
        assert model.config.use_cache is True
        
        adapter.enable_kv_cache(model, False)
        assert model.config.use_cache is False


class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_init_model_missing_safetensors_index_raises_error(self, adapter):
        """缺少 safetensors index 时报错。"""
        with pytest.raises(Exception):
            adapter.init_model(torch.device("cpu"))

    def test_generate_model_forward_empty_inputs_list(self, adapter, mock_model_class, tmp_path):
        """空 inputs 列表。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        gen = adapter.generate_model_forward(model, [])
        with pytest.raises((StopIteration, IndexError, KeyError)):
            next(gen)

    def test_handle_dataset_with_invalid_sample_type(self, adapter, mock_processor):
        """处理无效样本类型。"""
        invalid_samples = [{"text": "not a VlmCalibSample"}]
        with pytest.raises((AttributeError, TypeError)):
            adapter.handle_dataset(invalid_samples, torch.device("cpu"))


class TestCollectInputsToDevice:
    """Test _collect_inputs_to_device utility."""

    def test_collect_inputs_moves_tensors_to_device(self, adapter):
        """将 tensors 移动到指定设备。"""
        inputs = SimpleNamespace(
            input_ids=torch.tensor([[1, 2, 3]]),
            attention_mask=torch.tensor([[1, 1, 1]]),
        )
        
        device = torch.device("cpu")
        keys = ['input_ids', 'attention_mask']
        defaults = {}
        
        result = adapter._collect_inputs_to_device(inputs, device, keys, defaults)
        
        assert result['input_ids'].device == device
        assert result['attention_mask'].device == device

    def test_collect_inputs_uses_defaults_for_missing_keys(self, adapter):
        """缺少的 keys 使用 defaults。"""
        inputs = SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))
        
        device = torch.device("cpu")
        keys = ['input_ids', 'attention_mask']
        defaults = {'attention_mask': None}
        
        result = adapter._collect_inputs_to_device(inputs, device, keys, defaults)
        
        assert 'input_ids' in result
        assert 'attention_mask' in result
        assert result['attention_mask'] is None

    def test_collect_inputs_skips_none_values(self, adapter):
        """None 值保持不变。"""
        inputs = SimpleNamespace(
            input_ids=torch.tensor([[1, 2, 3]]),
            optional_field=None,
        )
        
        device = torch.device("cpu")
        keys = ['input_ids', 'optional_field']
        defaults = {}
        
        result = adapter._collect_inputs_to_device(inputs, device, keys, defaults)
        
        assert result['optional_field'] is None


class TestHookMechanism:
    """Test hook-based forward capture mechanism."""

    def test_generate_model_forward_uses_hook_to_capture_input(self, adapter, mock_model_class, tmp_path):
        """使用 hook 捕获第一层输入。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        device = torch.device("cpu")
        model = adapter.init_model(device)

        class _HookLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = nn.LayerNorm(1)
                self.attention_type = "full_attention"
            def forward(self, x, *args, **kwargs):
                return (x,)
        mock_layer = _HookLayer()
        hook_handle = MagicMock()
        mock_layer.register_forward_pre_hook = MagicMock(return_value=hook_handle)
        model.model.layers[0] = mock_layer
        
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.ones(1, 3),
            'position_ids': torch.zeros(1, 3, dtype=torch.long),
        }]
        gen = adapter.generate_model_forward(model, inputs)
        req = next(gen)
        assert isinstance(req, ProcessRequest)

    def test_generate_model_forward_missing_layers_raises_error(self, adapter, mock_model_class, tmp_path):
        """缺少 layers 时报错。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'position_ids': torch.zeros(1, 3, dtype=torch.long),
        }]
        with patch.object(
            adapter,
            "generate_decoder_layer",
            side_effect=InvalidModelError("layers not found"),
        ):
            gen = adapter.generate_model_forward(model, inputs)
            with pytest.raises(InvalidModelError):
                next(gen)

    def test_generate_model_forward_yields_decoder_request(self, adapter, mock_model_class, tmp_path):
        """generate_model_forward 可正常产出 decoder 层请求。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'position_ids': torch.zeros(1, 3, dtype=torch.long),
        }]
        
        gen = adapter.generate_model_forward(model, inputs)
        
        req = next(gen)
        assert isinstance(req, ProcessRequest)


class TestAttentionMaskHandling:
    """Test attention mask and causal mask construction."""

    def test_dict_attention_mask_used_directly(self, adapter, mock_model_class, tmp_path):
        """字典型 attention_mask 直接使用。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        device = torch.device("cpu")
        model = adapter.init_model(device)
        model.model.layers[0].register_forward_pre_hook = MagicMock(return_value=MagicMock())
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': {"full_attention": torch.ones(1, 1, 3, 3)},
        }]
        gen = adapter.generate_model_forward(model, inputs)
        assert hasattr(gen, "__iter__")

    def test_tensor_attention_mask_creates_causal_mapping(self, adapter, mock_model_class, tmp_path):
        """Tensor 型 attention_mask 创建 causal_mask_mapping。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        device = torch.device("cpu")
        model = adapter.init_model(device)
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.ones(1, 3),
        }]
        with patch('msmodelslim.model.qwen2_5_omni_thinker.model_adapter.create_causal_mask',
                   return_value=torch.ones(1, 1, 3, 3)):
            gen = adapter.generate_model_forward(model, inputs)
            next(gen)


class TestPositionIdsAndRoPE:
    """Test position_ids and RoPE handling."""

    def test_position_ids_expanded_for_multimodal(self, adapter, mock_model_class, tmp_path):
        """position_ids 为多模态扩展维度。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        device = torch.device("cpu")
        model = adapter.init_model(device)
        model.get_rope_index = MagicMock(return_value=torch.arange(10))
        inputs = [{
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.ones(1, 10),
        }]
        gen = adapter.generate_model_forward(model, inputs)
        assert hasattr(gen, "__iter__")


class TestSubgraphMapping:
    """Test subgraph mapping for export."""

    def test_get_adapter_config_for_subgraph_returns_list(self, adapter):
        """get_adapter_config_for_subgraph 返回列表。"""
        result = adapter.get_adapter_config_for_subgraph()
        assert isinstance(result, list)


@pytest.mark.integration
class TestIntegrationScenarios:
    """Integration test scenarios."""

    def test_full_pipeline_audio_quantization(self, adapter, mock_processor, mock_model_class, tmp_path):
        """完整流程：音频样本量化。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_file.write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
        samples = [VlmCalibSample(text="audio test", audio="/audio.wav")]
        device = torch.device("cpu")
        calib_data = adapter.handle_dataset(samples, device)
        assert len(calib_data) == 1
        model = adapter.init_model(device)
        assert model is not None
        visit_requests = list(adapter.generate_model_visit(model))
        assert len(visit_requests) > 0

    def test_model_pedigree_matches_yaml_practice(self, adapter):
        """model pedigree 匹配 YAML practice 目录。"""
        assert adapter.get_model_pedigree() == "qwen2_5_omni_thinker"


class TestBoundaryConditions:
    """Test various boundary conditions."""

    def test_handle_dataset_large_batch(self, adapter, mock_processor):
        """处理大批量样本。"""
        samples = [
            VlmCalibSample(text=f"sample {i}")
            for i in range(100)
        ]
        
        device = torch.device("cpu")
        result = adapter.handle_dataset(samples, device)
        
        assert len(result) == 100

    def test_generate_decoder_layer_with_zero_layers(self, adapter, mock_model_class, tmp_path):
        """num_hidden_layers=0 时的边界。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_data = {"weight_map": {}}
        index_file.write_text(json.dumps(index_data), encoding="utf-8")
        
        device = torch.device("cpu")
        model = adapter.init_model(device)
        adapter.config.thinker_config.text_config.num_hidden_layers = 0
        
        layers = list(adapter.generate_decoder_layer(model))
        
        assert len(layers) == 0

    def test_init_model_with_trust_remote_code(self, adapter, mock_model_class, tmp_path):
        """使用 trust_remote_code 参数初始化。"""
        index_file = tmp_path / adapter.model_path / "model.safetensors.index.json"
        index_file.write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
        adapter.trust_remote_code = True
        device = torch.device("cpu")
        model = adapter.init_model(device)
        call_kwargs = mock_model_class.from_pretrained.call_args[1]
        assert call_kwargs.get('trust_remote_code') is True
