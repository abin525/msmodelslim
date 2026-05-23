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
from unittest.mock import patch, Mock, MagicMock

import torch
import torch.nn as nn

from msmodelslim.core.const import DeviceType
from msmodelslim.model.deepseek_v4.model_adapter import DeepSeekV4ModelAdapter
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.core.graph import AdapterConfig


class DummyConfig:
    def __init__(self):
        self.num_hidden_layers = 2
        self.n_routed_experts = 2
        self.n_shared_experts = 1
        self.dim = 128
        self.q_lora_rank = 4


class DummyDecoderLayerV4(nn.Module):
    def __init__(self, layer_id=0, args=None):
        super().__init__()
        self.layer_id = layer_id
        self.args = args
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)


class DummyModelV4(nn.Module):
    def __init__(self, config=None, num_layers=None):
        super().__init__()
        if isinstance(config, DummyConfig):
            self.config = config
            num_layers = config.num_hidden_layers if num_layers is None else num_layers
        else:
            num_layers = config if isinstance(config, int) else 1
            self.config = None

        self.layers = nn.ModuleList([DummyDecoderLayerV4(layer_id=i, args=self.config) for i in range(num_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TestDeepSeekV4ModelAdapter(unittest.TestCase):
    def setUp(self):
        self.model_path = Path('.')
        self.model_type = 'DeepSeek-V4'
        self.dummy_config = DummyConfig()
        self.adapter_patcher = patch.object(DeepSeekV4ModelAdapter, '__init__', lambda x, model_path, model_type: None)

    def create_adapter(self, **kwargs):
        with self.adapter_patcher:
            adapter = DeepSeekV4ModelAdapter(model_path=self.model_path, model_type=self.model_type)
            adapter.config = self.dummy_config
            adapter.model_path = self.model_path
            for key, value in kwargs.items():
                setattr(adapter, key, value)
            return adapter

    def test_get_model_pedigree(self):
        adapter = self.create_adapter()
        self.assertEqual(adapter.get_model_pedigree(), 'deepseek_v4')

    def test_get_model_type(self):
        adapter = self.create_adapter(model_type=self.model_type)
        self.assertEqual(adapter.get_model_type(), self.model_type)

    def test_handle_dataset_calls_tokenizer(self):
        adapter = self.create_adapter()
        adapter._get_tokenized_data = Mock(return_value=['tokenized'])
        result = adapter.handle_dataset('ds', device=DeviceType.CPU)
        adapter._get_tokenized_data.assert_called_once_with('ds', DeviceType.CPU)
        self.assertEqual(result, ['tokenized'])

    @patch('msmodelslim.model.deepseek_v4.model_adapter.json_safe_load')
    @patch('msmodelslim.model.deepseek_v4.model_adapter.os.path.join')
    def test_get_weight_map(self, mock_join, mock_json_load):
        adapter = self.create_adapter()
        mock_json_load.return_value = {'weight_map': {'a': 'file1', 'b': 'file2'}}
        mock_join.return_value = self.model_path / 'model.safetensors.index.json'

        result = adapter.get_weight_map()

        mock_join.assert_called_once_with(self.model_path, 'model.safetensors.index.json')
        mock_json_load.assert_called_once()
        self.assertEqual(result, {'a': 'file1', 'b': 'file2'})

        adapter.get_weight_map()
        self.assertEqual(mock_json_load.call_count, 1)

    def test_get_state_dict_single_file(self):
        adapter = self.create_adapter()
        adapter.get_weight_map = Mock(return_value={'layer.weight': 'file1.safetensors', 'layer.bias': 'file1.safetensors'})

        mock_module = Mock(spec=nn.Module)
        mock_module.named_parameters.return_value = [('layer.weight', Mock()), ('layer.bias', Mock())]

        mock_file = MagicMock()
        mock_file.get_tensor.side_effect = lambda name: f'tensor_{name}'

        with patch('msmodelslim.model.deepseek_v4.model_adapter.get_valid_read_path', side_effect=lambda x, **kwargs: x), \
                patch('msmodelslim.model.deepseek_v4.model_adapter.safe_open', return_value=Mock(__enter__=Mock(return_value=mock_file), __exit__=Mock(return_value=False))):
            result = adapter.get_state_dict(mock_module)

        self.assertEqual(result['layer.weight'], 'tensor_layer.weight')
        self.assertEqual(result['layer.bias'], 'tensor_layer.bias')

    def test_get_state_dict_multiple_files(self):
        adapter = self.create_adapter()
        adapter.get_weight_map = Mock(return_value={
            'layer1.weight': 'file1.safetensors',
            'layer1.bias': 'file1.safetensors',
            'layer2.weight': 'file2.safetensors',
            'layer2.bias': 'file2.safetensors'
        })

        mock_module = Mock(spec=nn.Module)
        mock_module.named_parameters.return_value = [
            ('layer1.weight', Mock()), ('layer1.bias', Mock()),
            ('layer2.weight', Mock()), ('layer2.bias', Mock())
        ]

        def safe_open_side_effect(path, framework, device):
            mock_file = MagicMock()
            mock_file.get_tensor.side_effect = lambda name: f'tensor_{name}'
            mock_context = Mock()
            mock_context.__enter__.return_value = mock_file
            mock_context.__exit__.return_value = False
            return mock_context

        with patch('msmodelslim.model.deepseek_v4.model_adapter.get_valid_read_path', side_effect=lambda x, **kwargs: x), \
                patch('msmodelslim.model.deepseek_v4.model_adapter.safe_open', side_effect=safe_open_side_effect):
            result = adapter.get_state_dict(mock_module)

        self.assertEqual(result['layer1.weight'], 'tensor_layer1.weight')
        self.assertEqual(result['layer2.bias'], 'tensor_layer2.bias')

    def test_get_state_dict_file_not_found(self):
        adapter = self.create_adapter()
        adapter.get_weight_map = Mock(return_value={'layer.weight': 'missing.safetensors'})

        mock_module = Mock(spec=nn.Module)
        mock_module.named_parameters.return_value = [('layer.weight', Mock())]

        with patch('msmodelslim.model.deepseek_v4.model_adapter.get_valid_read_path', side_effect=FileNotFoundError('not found')):
            with self.assertRaises(FileNotFoundError):
                adapter.get_state_dict(mock_module)

    @patch('msmodelslim.model.deepseek_v4.model_adapter.get_mtp_layer')
    @patch('msmodelslim.model.deepseek_v4.model_adapter.wrap_mtp_decoder')
    @patch('msmodelslim.model.deepseek_v4.model_adapter.get_logger')
    def test_load_mtp_if_not_load_when_missing(self, mock_get_logger, mock_wrap, mock_get_mtp):
        adapter = self.create_adapter()
        dummy_decoder = DummyDecoderLayerV4()

        adapter.load_mtp_if_not_load(dummy_decoder, layer_prefix='layers.1')

        mock_get_mtp.assert_called_once_with(config=self.dummy_config, model_path=self.model_path, layer_prefix='layers.1', mtp_layer_prefix='layers.1.')
        mock_wrap.assert_called_once_with(mtp_decoder=dummy_decoder, mtp_layer=mock_get_mtp.return_value)
        mock_get_logger.return_value.info.assert_any_call('Creating MTP layer')

    @patch('msmodelslim.model.deepseek_v4.model_adapter.get_mtp_layer')
    def test_load_mtp_if_not_load_when_exists(self, mock_get_mtp):
        adapter = self.create_adapter()
        dummy_decoder = DummyDecoderLayerV4()
        dummy_decoder.enorm = nn.Linear(1, 1)

        adapter.load_mtp_if_not_load(dummy_decoder, layer_prefix='layers.1')
        mock_get_mtp.assert_not_called()

    @patch('msmodelslim.model.deepseek_v4.model_adapter.auto_dequant_state_dict')
    def test_load_decoder_if_not_exist_when_missing(self, mock_auto_dequant):
        adapter = self.create_adapter()
        adapter.get_state_dict = Mock(return_value={})
        adapter.config.num_hidden_layers = 2

        template_model = DummyModelV4(num_layers=1, config=self.dummy_config)
        dummy_model = DummyModelV4(num_layers=1, config=self.dummy_config)
        dummy_model.layers = template_model.layers

        result = adapter.load_decoder_if_not_exist(model=dummy_model, layer_prefix='layers.1', idx=1)

        self.assertIsInstance(result, DummyDecoderLayerV4)
        self.assertEqual(len(dummy_model.layers), 2)
        mock_auto_dequant.assert_called_once_with('layers.1', {}, str(self.model_path), mtp_layer_prefix='layers.1.')

    @patch('msmodelslim.model.deepseek_v4.model_adapter.auto_dequant_state_dict')
    def test_load_decoder_if_not_exist_when_exists(self, mock_auto_dequant):
        adapter = self.create_adapter()
        dummy_model = DummyModelV4(num_layers=1, config=self.dummy_config)

        result = adapter.load_decoder_if_not_exist(model=dummy_model, layer_prefix='layers.0', idx=0)

        self.assertEqual(result, dummy_model.get_submodule('layers.0'))
        mock_auto_dequant.assert_not_called()

    def test_generate_decoder_layer(self):
        adapter = self.create_adapter(config=Mock(num_hidden_layers=3))
        mock_decoders = [DummyDecoderLayerV4(layer_id=0), DummyDecoderLayerV4(layer_id=1), DummyDecoderLayerV4(layer_id=2)]
        adapter.load_decoder_if_not_exist = Mock(side_effect=mock_decoders)
        adapter.load_mtp_if_not_load = Mock()

        layers = list(adapter.generate_decoder_layer(model=Mock()))

        self.assertEqual([name for name, _ in layers], ['layers.0', 'layers.1', 'layers.2'])
        adapter.load_mtp_if_not_load.assert_called_once_with(mock_decoders[2], layer_prefix='layers.2')

    def test_get_adapter_config_for_subgraph(self):
        adapter = self.create_adapter()
        adapter.config.num_hidden_layers = 3
        adapter.config.n_routed_experts = 2
        adapter.config.n_shared_experts = 1

        configs = adapter.get_adapter_config_for_subgraph()

        self.assertEqual(len(configs), 18)
        self.assertEqual(configs[0].mapping.source, 'layers.0.ffn.shared_experts.w3')
        self.assertEqual(configs[3].mapping.source, 'layers.0.attn.wo_a')
        self.assertIn('layers.1.attn.wq_a', configs[4].mapping.targets)

    def test_get_ln_fuse_map(self):
        adapter = self.create_adapter()
        adapter.config.num_hidden_layers = 2
        adapter.config.n_routed_experts = 2
        adapter.config.n_shared_experts = 1

        pre_ln_map, ln_map = adapter.get_ln_fuse_map()

        self.assertEqual(pre_ln_map, {'norm': ['head']})
        self.assertIn('layers.0.ffn_norm', ln_map)
        self.assertIn('layers.1.enorm', ln_map)
        self.assertEqual(ln_map['layers.1.enorm'], ['layers.1.e_proj'])

    @patch('msmodelslim.model.deepseek_v4.model_adapter.QuaRotInterface.get_rotate_command')
    def test_get_rotate_map(self, mock_rotate_cmd):
        adapter = self.create_adapter()
        adapter.config.num_hidden_layers = 2
        mock_rotate_cmd.side_effect = ['rot_a', 'rot_b']

        pre_run_list, rot_pairs = adapter.get_rotate_map(block_size=128)

        self.assertEqual(len(pre_run_list), 1)
        self.assertEqual(len(rot_pairs), 2)
        self.assertTrue(any('layers.0.attn.wq_a' in pair.right_rot for pair in rot_pairs))
        self.assertEqual(mock_rotate_cmd.call_count, 2)

    def test_ascendv1_save_module_preprocess_replaces_mtp_prefix(self):
        adapter = self.create_adapter()
        adapter.config.num_hidden_layers = 3
        prefix, module = adapter.ascendv1_save_module_preprocess('layers.2.some', nn.Linear(1, 1), Mock())
        self.assertEqual(prefix, 'mtp.0.some')

    @patch('msmodelslim.model.deepseek_v4.model_adapter.Transformer', new=DummyModelV4)
    @patch('msmodelslim.model.deepseek_v4.model_adapter.auto_dequant_state_dict')
    @patch('msmodelslim.model.deepseek_v4.model_adapter.get_logger')
    @patch('torch.set_default_dtype')
    def test_init_model(self, mock_set_dtype, mock_get_logger, mock_auto_dequant):
        adapter = self.create_adapter()
        adapter.config.num_hidden_layers = 2
        adapter.get_state_dict = Mock(return_value={})

        model = adapter.init_model(device=DeviceType.CPU)

        self.assertIsInstance(model, DummyModelV4)
        self.assertEqual(adapter.config.num_hidden_layers, 2)
        mock_set_dtype.assert_called_once_with(torch.bfloat16)
        mock_auto_dequant.assert_called_once()
        mock_get_logger.return_value.info.assert_any_call('Model with 2 layers totally')
