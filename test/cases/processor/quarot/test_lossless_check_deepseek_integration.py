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

from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.model.common.lossless_check import LOSSLESS_CHECK_MTP_REQUEST
from msmodelslim.model.deepseek_v3.model_adapter import DeepSeekV3ModelAdapter
from msmodelslim.processor.container.lossless_check import (
    LosslessCheckProcessor,
    LosslessCheckProcessorConfig,
)
from msmodelslim.processor.quarot.offline_quarot.quarot import QuaRotProcessorConfig
from msmodelslim.processor.quarot.offline_quarot.quarot_interface import RotSide
from msmodelslim.utils.exception import UnexpectedError


ROTATION = torch.tensor(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
)


class DeepseekV3DecoderLayer(nn.Module):
    def __init__(self, hidden_size=4, vocab_size=16, mtp=False, dormant=False):
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        if mtp:
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.enorm = nn.Identity()
            self.hnorm = nn.Identity()
            self.eh_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        if dormant:
            self.unused_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states, **_kwargs):
        return (hidden_states + self.o_proj(self.q_proj(hidden_states)),)


class _TinyDeepSeek(nn.Module):
    def __init__(self, dormant=False, hidden_size=4, vocab_size=16):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList(
            [
                DeepseekV3DecoderLayer(hidden_size, vocab_size),
                DeepseekV3DecoderLayer(hidden_size, vocab_size, mtp=True, dormant=dormant),
            ]
        )
        self.model.norm = nn.Identity()
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids, **_kwargs):
        hidden_states = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)[0]
        return self.lm_head(self.model.norm(hidden_states))


def _generate_tiny_deepseek_decoder_layer(_adapter, model):
    return [(f"model.layers.{index}", layer) for index, layer in enumerate(model.model.layers)]


def _get_empty_ln_fuse_map(_adapter):
    return {}, {}


def _get_empty_bake_names(_adapter):
    return [], []


def _get_tiny_deepseek_rotate_map(adapter, block_size):
    del block_size
    right = {"lm_head": ROTATION}
    left = {}
    for index in range(adapter.config.num_hidden_layers):
        right[f"model.layers.{index}.q_proj"] = ROTATION
        left[f"model.layers.{index}.o_proj"] = ROTATION
    final = adapter.config.num_hidden_layers - 1
    right[f"model.layers.{final}.embed_tokens"] = ROTATION
    right[f"model.layers.{final}.eh_proj"] = torch.block_diag(ROTATION, ROTATION)
    left[f"model.layers.{final}.eh_proj"] = ROTATION
    pre_run = adapter.RotatePair(left_rot={}, right_rot={"model.embed_tokens": ROTATION})
    return [pre_run], [adapter.RotatePair(left_rot=left, right_rot=right)]


def _preprocess_tiny_deepseek_mtp(_adapter, model, mtp_decoder, inputs, args, kwargs):
    pre_hidden_states = args[0]
    logits = model.lm_head(model.model.norm(pre_hidden_states)).float()
    input_ids = inputs["input_ids"].clone()
    input_ids[:, -1] = logits[:, -1, :].argmax(dim=-1)
    input_embeds = mtp_decoder.enorm(mtp_decoder.embed_tokens(input_ids))
    hidden_states = mtp_decoder.hnorm(pre_hidden_states)
    hidden_states = mtp_decoder.eh_proj(torch.cat([input_embeds, hidden_states], dim=-1))
    return (hidden_states,), kwargs


def _build_tiny_deepseek_adapter(model):
    adapter = object.__new__(DeepSeekV3ModelAdapter)
    adapter.config = SimpleNamespace(num_hidden_layers=len(model.model.layers), hidden_size=4)
    methods = {
        "generate_decoder_layer": _generate_tiny_deepseek_decoder_layer,
        "get_ln_fuse_map": _get_empty_ln_fuse_map,
        "get_bake_names": _get_empty_bake_names,
        "get_rotate_map": _get_tiny_deepseek_rotate_map,
        "mtp_preprocess": _preprocess_tiny_deepseek_mtp,
    }
    for name, method in methods.items():
        setattr(adapter, name, MethodType(method, adapter))
    return adapter


def _build(model, adapter):
    return LosslessCheckProcessor(
        model,
        LosslessCheckProcessorConfig(configs=[QuaRotProcessorConfig(block_size=-1, export_extra_info=False)]),
        adapter,
    )


def _run(processor, adapter, model, *, remove_target=None, remove_side=None):
    processor.pre_run()
    if remove_target is not None:
        quarot = processor.processors[0]
        quarot.rotate_commands = [
            command
            for command in quarot.rotate_commands
            if not (command.target == remove_target and (remove_side is None or command.side == remove_side))
        ]

    generator = adapter.generate_model_forward(
        model,
        {"input_ids": torch.tensor([[2, 4, 6]])},
    )
    response = None
    while True:
        try:
            request = generator.send(response)
        except StopIteration:
            break
        batch = BatchProcessRequest(request.name, request.module, [(request.args, request.kwargs)], None)
        processor.process(batch)
        response = batch.outputs[0]
    processor.post_run()


@pytest.mark.parametrize("seed", [11, 17, 23])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_deepseek_tiny_mtp_preprocess_and_decoder_form_one_lossless_boundary(dtype, seed):
    torch.manual_seed(seed)
    model = _TinyDeepSeek().to(dtype=dtype)
    adapter = _build_tiny_deepseek_adapter(model)
    processor = _build(model, adapter)

    _run(processor, adapter, model)

    checked = {check["structure"] for check in processor.result["checks"]}
    assert processor.result["passed"]
    assert "model.layers.1.eh_proj" in checked
    assert "model.layers.1.q_proj" in checked
    assert "lm_head" in checked
    assert any(check["reference_dtype"] == str(dtype) for check in processor.result["checks"])
    assert any(check["request"] == LOSSLESS_CHECK_MTP_REQUEST for check in processor.result["checks"])


def test_deepseek_tiny_deleted_mtp_eh_proj_right_rotation_is_detected():
    torch.manual_seed(11)
    model = _TinyDeepSeek()
    adapter = _build_tiny_deepseek_adapter(model)
    processor = _build(model, adapter)

    with pytest.raises(UnexpectedError, match="model.layers.1.eh_proj"):
        _run(
            processor,
            adapter,
            model,
            remove_target="model.layers.1.eh_proj",
            remove_side=RotSide.RIGHT,
        )

    assert processor.result["anomalies"][0]["structure"] == "model.layers.1.eh_proj"


def test_deepseek_unrouted_linear_is_reported_as_unexecuted_not_passed():
    torch.manual_seed(11)
    model = _TinyDeepSeek(dormant=True)
    adapter = _build_tiny_deepseek_adapter(model)
    processor = _build(model, adapter)

    with pytest.raises(UnexpectedError, match="unexecuted targets"):
        _run(processor, adapter, model)

    assert "model.layers.1.unused_proj" in processor.result["unexecuted_targets"]
    assert not processor.result["passed"]
