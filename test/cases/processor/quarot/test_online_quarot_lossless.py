#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of the License at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.model.wan2_2.base_model_adapter import Wan2_2BaseModelAdapter
from msmodelslim.processor.lossless.processor import (
    LosslessCheckProcessor,
    LosslessCheckProcessorConfig,
)
from msmodelslim.processor.quarot.online_quarot.online_quarot import (
    OnlineQuaRotProcessorConfig,
)
from msmodelslim.processor.quarot.online_quarot.online_quarot_interface import (
    OnlineQuaRotInterface,
    RotationConfig,
)
from msmodelslim.utils.exception import UnexpectedError


R90 = torch.tensor([[0.0, -1.0], [1.0, 0.0]])


class _OnlineAdapter(OnlineQuaRotInterface):
    def __init__(self, configs):
        self.configs = configs

    def get_online_rotation_configs(self, model=None):
        del model
        return self.configs

    def generate_model_forward(self, _model, _inputs):
        yield


class _InputOfflineModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_rotation = nn.Identity()
        self.linear = nn.Linear(2, 2, bias=True)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[1.25, -0.5], [0.75, 2.0]]))
            self.linear.bias.copy_(torch.tensor([0.25, -0.75]))

    def forward(self, hidden_states):
        return self.linear(self.input_rotation(hidden_states))


class _SingleLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=True)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[0.5, 1.5], [-1.0, 0.25]]))
            self.linear.bias.copy_(torch.tensor([0.1, -0.2]))

    def forward(self, hidden_states):
        return self.linear(hidden_states)


class _ReplaceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.rotation = nn.Identity()

    def forward(self, hidden_states):
        return self.rotation(hidden_states)


class _WanAttentionLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(2, 2, bias=False)
        self.k_proj = nn.Linear(2, 2, bias=False)
        self.q_rot = nn.Identity()
        self.k_rot = nn.Identity()
        with torch.no_grad():
            self.q_proj.weight.copy_(torch.tensor([[1.0, 0.5], [-0.25, 1.25]]))
            self.k_proj.weight.copy_(torch.tensor([[0.75, -1.0], [1.5, 0.25]]))

    def forward(self, hidden_states):
        query = self.q_rot(self.q_proj(hidden_states))
        key = self.k_rot(self.k_proj(hidden_states))
        return (query * key).sum(dim=-1)


class WanSelfAttention(nn.Module):
    def __init__(self, hidden_size=4, num_heads=2):
        super().__init__()
        self.head_dim = hidden_size // num_heads
        self.num_heads = num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states):
        shape = (*hidden_states.shape[:-1], self.num_heads, self.head_dim)
        query = self.q_rot(self.q_proj(hidden_states).reshape(shape))
        key = self.k_rot(self.k_proj(hidden_states).reshape(shape))
        return (query * key).sum(dim=(-1, -2))


class WanCrossAttention(WanSelfAttention):
    pass


class _TinyWan2Point2(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = WanSelfAttention()
        self.cross_attn = WanCrossAttention()

    def forward(self, hidden_states):
        return self.self_attn(hidden_states) + self.cross_attn(hidden_states)


def _processor(model, configs):
    return LosslessCheckProcessor(
        model,
        LosslessCheckProcessorConfig(configs=[OnlineQuaRotProcessorConfig()]),
        _OnlineAdapter(configs),
    )


def _wan_processor(model):
    adapter = object.__new__(Wan2_2BaseModelAdapter)
    return LosslessCheckProcessor(
        model,
        LosslessCheckProcessorConfig(configs=[OnlineQuaRotProcessorConfig()]),
        adapter,
    )


def _request(model):
    return BatchProcessRequest(
        name="",
        module=model,
        datas=[
            (
                (torch.tensor([[0.75, -1.25], [1.5, 0.25]]),),
                {},
            )
        ],
        outputs=None,
    )


def _wan_request(model):
    return BatchProcessRequest(
        name="",
        module=model,
        datas=[
            (
                (
                    torch.tensor(
                        [
                            [0.75, -1.25, 0.5, -0.75],
                            [1.5, 0.25, -0.5, 1.25],
                        ],
                        dtype=torch.bfloat16,
                    ),
                ),
                {},
            )
        ],
        outputs=None,
    )


def _run(processor, model, request=None):
    processor.pre_run()
    request = request or _request(model)
    processor.process(request)
    processor.post_run()
    return request


def test_input_and_offline_right_form_one_lossless_non_symmetric_chain():
    model = _InputOfflineModel()
    processor = _processor(
        model,
        {
            "input_rotation": RotationConfig(
                rotation_type="input",
                rotation_matrix=R90,
            ),
            "linear": RotationConfig(
                rotation_type="offline",
                rotation_matrix=R90,
                rotation_side="right",
            ),
        },
    )

    _run(processor, model)

    assert processor.result["passed"] is True
    assert processor.result["checked_targets"] == [
        "input_rotation",
        "linear",
    ]


def test_offline_left_rotation_is_aligned_in_output_space():
    model = _SingleLinearModel()
    processor = _processor(
        model,
        {
            "linear": RotationConfig(
                rotation_type="offline",
                rotation_matrix=R90,
                rotation_side="left",
            )
        },
    )

    _run(processor, model)

    assert processor.result["passed"] is True


@pytest.mark.parametrize("rotation_type", ["output", "replace"])
def test_output_space_online_rotation_is_lossless(rotation_type):
    model = _SingleLinearModel() if rotation_type == "output" else _ReplaceModel()
    target = "linear" if rotation_type == "output" else "rotation"
    processor = _processor(
        model,
        {
            target: RotationConfig(
                rotation_type=rotation_type,
                rotation_matrix=R90,
            )
        },
    )

    _run(processor, model)

    assert processor.result["passed"] is True


def test_wan_style_shared_qk_replace_rotation_preserves_attention_result():
    model = _WanAttentionLike()
    processor = _processor(
        model,
        {
            "q_rot": RotationConfig(
                rotation_type="replace",
                rotation_matrix=R90,
            ),
            "k_rot": RotationConfig(
                rotation_type="replace",
                rotation_matrix=R90,
            ),
        },
    )

    _run(processor, model)

    assert processor.result["passed"] is True
    assert processor.result["checked_targets"] == ["k_rot", "q_rot"]


def test_wan_style_execution_matrix_fault_is_not_hidden_by_theoretical_plan():
    model = _WanAttentionLike()
    processor = _processor(
        model,
        {
            "q_rot": RotationConfig(
                rotation_type="replace",
                rotation_matrix=R90,
            ),
            "k_rot": RotationConfig(
                rotation_type="replace",
                rotation_matrix=R90,
            ),
        },
    )
    processor.pre_run()
    processor.processor.rotation_infos["q_rot"].rotation_matrix.copy_(torch.eye(2))

    with pytest.raises(UnexpectedError, match="metric_threshold_exceeded"):
        processor.process(_request(model))

    assert processor.result["passed"] is False
    assert processor.result["anomalies"][0]["structure"] == "q_rot"


def test_wan2_2_adapter_generated_shared_qk_rotations_pass_end_to_end():
    model = _TinyWan2Point2().to(torch.bfloat16)
    processor = _wan_processor(model)

    _run(processor, model, _wan_request(model))

    assert processor.result["passed"] is True
    assert processor.result["checked_targets"] == [
        "cross_attn.k_rot",
        "cross_attn.q_rot",
        "self_attn.k_rot",
        "self_attn.q_rot",
    ]
    assert torch.equal(
        processor.processor._lossless_rotation_infos["self_attn.q_rot"].rotation_matrix,
        processor.processor._lossless_rotation_infos["self_attn.k_rot"].rotation_matrix,
    )


def test_wan2_2_adapter_generated_rotation_fault_reports_exact_structure():
    model = _TinyWan2Point2().to(torch.bfloat16)
    processor = _wan_processor(model)
    processor.pre_run()
    processor.processor.rotation_infos["cross_attn.q_rot"].rotation_matrix.copy_(torch.eye(2))

    with pytest.raises(
        UnexpectedError,
        match="cross_attn.q_rot.*metric_threshold_exceeded",
    ):
        processor.process(_wan_request(model))

    anomaly = processor.result["anomalies"][0]
    assert anomaly["structure"] == "cross_attn.q_rot"
    assert anomaly["side"] == "output"
    assert anomaly["reason"] == "metric_threshold_exceeded"
