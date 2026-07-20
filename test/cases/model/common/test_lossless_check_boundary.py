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

from types import MethodType

import torch
from torch import nn

from msmodelslim.model.deepseek_v3.model_adapter import DeepSeekV3ModelAdapter
from msmodelslim.model.common.lossless_check import (
    LOSSLESS_CHECK_MTP_REQUEST,
    LOSSLESS_CHECK_OUTPUT_HEAD_REQUEST,
    LosslessCheckOutputHead,
)
from msmodelslim.model.qwen3.model_adapter import Qwen3ModelAdapter


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states, **_kwargs):
        return (self.proj(hidden_states),)


class _TinyQwen3(nn.Module):
    def __init__(self, hidden_size=4, vocab_size=8):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList([Qwen3DecoderLayer(hidden_size) for _ in range(2)])
        self.model.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids):
        hidden_states = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)[0]
        return self.lm_head(self.model.norm(hidden_states))


def _generate_deepseek_decoder_layer(_adapter, model):
    return [(f"model.layers.{index}", layer) for index, layer in enumerate(model.model.layers)]


def _preprocess_deepseek_mtp(adapter, model, mtp_decoder, inputs, args, kwargs):
    del model, mtp_decoder, inputs
    adapter.mtp_called = True
    return args, kwargs


def _build_deepseek_adapter():
    adapter = object.__new__(DeepSeekV3ModelAdapter)
    adapter.config = type("Config", (), {"num_hidden_layers": 2})()
    adapter.mtp_called = False
    adapter.generate_decoder_layer = MethodType(_generate_deepseek_decoder_layer, adapter)
    object.__setattr__(adapter, "mtp_preprocess", MethodType(_preprocess_deepseek_mtp, adapter))
    return adapter


def _build_adapter():
    return object.__new__(Qwen3ModelAdapter)


def _run_request_names(generator):
    names = []
    response = None
    while True:
        try:
            request = generator.send(response)
        except StopIteration:
            return names
        names.append(request.name)
        response = request.module(*request.args, **request.kwargs)


def test_output_head_boundary_exposes_actual_modules_without_reparenting():
    model = _TinyQwen3()
    before_model_modules = tuple(model.named_modules())
    boundary = LosslessCheckOutputHead(
        model.model.norm,
        model.lm_head,
        norm_name="model.norm",
        head_name="lm_head",
    )
    hidden_states = torch.randn(2, 3, 4)

    output = boundary(hidden_states)

    assert torch.allclose(output, model.lm_head(model.model.norm(hidden_states)))
    assert boundary.lossless_check_modules == {
        "model.norm": model.model.norm,
        "lm_head": model.lm_head,
    }
    assert tuple(model.named_modules()) == before_model_modules
    assert not tuple(boundary.named_parameters())


def test_qwen3_adapter_inserts_output_head_boundary_only_when_enabled():
    model = _TinyQwen3()
    adapter = _build_adapter()
    input_ids = torch.tensor([[1, 2, 3]])

    disabled_visit_names = [request.name for request in adapter.generate_model_visit(model)]
    assert disabled_visit_names == ["model.layers.0", "model.layers.1"]
    assert _run_request_names(adapter.generate_model_forward(model, {"input_ids": input_ids})) == [
        "model.layers.0",
        "model.layers.1",
    ]

    adapter.enable_lossless_check_requests(True)
    enabled_visit_names = [request.name for request in adapter.generate_model_visit(model)]
    assert enabled_visit_names == [
        "model.layers.0",
        "model.layers.1",
        LOSSLESS_CHECK_OUTPUT_HEAD_REQUEST,
    ]

    generator = adapter.generate_model_forward(model, {"input_ids": input_ids})
    first = next(generator)
    first_output = first.module(*first.args, **first.kwargs)
    second = generator.send(first_output)
    second_output = second.module(*second.args, **second.kwargs)
    boundary_request = generator.send(second_output)

    assert boundary_request.name == LOSSLESS_CHECK_OUTPUT_HEAD_REQUEST
    assert boundary_request.module.lossless_check_modules["lm_head"] is model.lm_head
    assert torch.allclose(
        boundary_request.module(*boundary_request.args, **boundary_request.kwargs),
        model.lm_head(model.model.norm(second_output[0])),
    )


def test_deepseek_adapter_wraps_preprocess_and_decoder_in_one_checked_request():
    model = _TinyQwen3()
    adapter = _build_deepseek_adapter()
    adapter.enable_lossless_check_requests(True)
    input_ids = torch.tensor([[1, 2, 3]])

    visit_names = [request.name for request in adapter.generate_model_visit(model)]
    assert visit_names == [
        "model.layers.0",
        LOSSLESS_CHECK_MTP_REQUEST,
    ]

    generator = adapter.generate_model_forward(model, {"input_ids": input_ids})
    first = next(generator)
    first_output = first.module(*first.args, **first.kwargs)
    mtp_request = generator.send(first_output)
    mtp_output = mtp_request.module(*mtp_request.args, **mtp_request.kwargs)

    assert mtp_request.name == LOSSLESS_CHECK_MTP_REQUEST
    assert mtp_request.module.lossless_check_modules["model.layers.1"] is model.model.layers[1]
    assert adapter.mtp_called
    assert torch.equal(mtp_output[0], model.model.layers[1](first_output[0])[0])


def test_deepseek_adapter_keeps_original_final_mtp_request_when_check_is_disabled():
    model = _TinyQwen3()
    adapter = _build_deepseek_adapter()
    input_ids = torch.tensor([[1, 2, 3]])

    assert [request.name for request in adapter.generate_model_visit(model)] == [
        "model.layers.0",
        "model.layers.1",
    ]
    assert _run_request_names(adapter.generate_model_forward(model, {"input_ids": input_ids})) == [
        "model.layers.0",
        "model.layers.1",
    ]
    assert adapter.mtp_called
