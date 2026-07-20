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
MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.runner.generated_runner import KEY_DATA_LOADER
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.model.deepseek_v3.model_adapter import DeepSeekV3ModelAdapter
from msmodelslim.processor.container.lossless_check import (
    LosslessCheckProcessor,
    LosslessCheckProcessorConfig,
)
from msmodelslim.processor.quarot.offline_quarot.quarot import QuaRotProcessorConfig
from msmodelslim.utils.cache.memory import clear_cache


ROTATION = torch.tensor(
    [
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=torch.float32,
)


class _LazyStreamingBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 4)
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.o_proj = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            values = torch.arange(128, dtype=torch.float32).reshape(32, 4) / 128
            self.embed_tokens.weight.copy_(values)
            self.q_proj.weight.copy_(torch.eye(4))
            self.o_proj.weight.copy_(torch.eye(4))

    def forward(self, hidden_states, **_kwargs):
        return (self.o_proj(self.q_proj(hidden_states)),)


class _LazyStreamingModel(nn.Module):
    def __init__(self, num_hidden_layers=2):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=32,
            hidden_size=4,
            num_hidden_layers=num_hidden_layers,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32, 4)
        self.model.layers = nn.ModuleList([_LazyStreamingBlock()])
        self.model.norm = nn.Identity()
        self.lm_head = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            values = torch.arange(128, dtype=torch.float32).reshape(32, 4) / 128
            self.model.embed_tokens.weight.copy_(values)
            self.lm_head.weight.copy_(torch.eye(4))

    def forward(self, input_ids, **_kwargs):
        hidden_states = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)[0]
        return hidden_states


class _LazyStreamingAdapter(DeepSeekV3ModelAdapter):  # pylint: disable=too-many-ancestors
    def __init__(self, model):
        self.model = model
        self.config = model.config

    def get_ln_fuse_map(self):
        return {}, {}

    def get_bake_names(self):
        return [], []

    def get_rotate_map(self, block_size):
        del block_size
        left_rot = {}
        right_rot = {"lm_head": ROTATION}
        for layer_index in range(self.config.num_hidden_layers):
            right_rot[f"model.layers.{layer_index}.q_proj"] = ROTATION
            left_rot[f"model.layers.{layer_index}.o_proj"] = ROTATION
        final_layer = self.config.num_hidden_layers - 1
        right_rot[f"model.layers.{final_layer}.embed_tokens"] = ROTATION
        return [self.RotatePair(left_rot={}, right_rot={"model.embed_tokens": ROTATION})], [
            self.RotatePair(left_rot=left_rot, right_rot=right_rot)
        ]

    def handle_dataset(self, dataset, device=DeviceType.CPU):
        del device
        return [{"input_ids": torch.tensor([sample])} for sample in dataset]

    def generate_model_visit(self, model):
        for name, layer in self.generate_decoder_layer(model):
            yield ProcessRequest(name, layer, (), {})

    def generate_decoder_layer(self, model):
        for layer_index in range(model.config.num_hidden_layers):
            layer = self._load_layer(model, layer_index)
            yield f"model.layers.{layer_index}", layer

    def mtp_preprocess(self, model, mtp_decoder, inputs, args, kwargs):
        hidden_states = args[0]
        logits = model.lm_head(model.model.norm(hidden_states))
        token_ids = logits[:, -1, :].argmax(dim=-1)
        hidden_states = hidden_states + mtp_decoder.embed_tokens(token_ids).unsqueeze(1)
        return (hidden_states,), kwargs

    def enable_kv_cache(self, model, need_kv_cache):
        del model, need_kv_cache

    @staticmethod
    def _load_layer(model, layer_index):
        while len(model.model.layers) <= layer_index:
            model.model.layers.append(_LazyStreamingBlock())
        return model.model.layers[layer_index]


class _RecordingLayerWiseRunner(LayerWiseRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.units = []

    def build_process_unit(self, *args, **kwargs):
        self.units = super().build_process_unit(*args, **kwargs)
        return self.units


def _run_layer_wise(num_hidden_layers):
    clear_cache(KEY_DATA_LOADER)
    try:
        model = _LazyStreamingModel(num_hidden_layers=num_hidden_layers)
        adapter = _LazyStreamingAdapter(model)
        runner = _RecordingLayerWiseRunner(adapter=adapter, offload_device="meta")
        runner.add_processor(
            LosslessCheckProcessorConfig(configs=[QuaRotProcessorConfig(block_size=-1, export_extra_info=False)])
        )
        runner.run(
            model=model,
            calib_data=[[1, 3, 5, 7], [2, 4, 6, 8]],
            device=DeviceType.CPU,
        )
        processor = next(unit.processor for unit in runner.units if isinstance(unit.processor, LosslessCheckProcessor))
        return model, adapter, processor
    finally:
        clear_cache(KEY_DATA_LOADER)


@pytest.mark.parametrize("num_hidden_layers", [1, 2])
def test_layer_wise_runner_checks_lazy_loaded_layers_mtp_tail_and_offloads(num_hidden_layers):
    model, adapter, processor = _run_layer_wise(num_hidden_layers)

    checked = set(processor.result["checked_targets"])
    assert processor.result["passed"]
    assert not processor.result["missing_targets"]
    assert not processor.result["unexecuted_targets"]
    assert "model.layers.0.q_proj" in checked
    assert f"model.layers.{num_hidden_layers - 1}.o_proj" in checked
    assert "lm_head" in checked
    assert len(model.model.layers) == num_hidden_layers
    assert all(next(layer.parameters()).device.type == "meta" for layer in model.model.layers)
    assert not adapter.is_lossless_check_requests_enabled()
