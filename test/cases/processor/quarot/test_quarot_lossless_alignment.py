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

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.container.lossless_protocol import StructureIORecord
from msmodelslim.processor.quarot.offline_quarot.quarot_interface import RotSide, RotateCommand
from msmodelslim.processor.quarot.offline_quarot.quarot_lossless import QuaRotLosslessCheckSession


R90 = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
REFLECT = torch.tensor([[1.0, 0.0], [0.0, -1.0]])


class _Scope(nn.Module):
    def __init__(self, in_features=2, out_features=2, with_norm=False):
        super().__init__()
        if with_norm:
            self.norm = nn.LayerNorm(in_features)
        self.linear = nn.Linear(in_features, out_features, bias=True)

    def forward(self, hidden_states):
        if hasattr(self, "norm"):
            hidden_states = self.norm(hidden_states)
        return self.linear(hidden_states)


class _Model(nn.Module):
    def __init__(self, in_features=2, out_features=2, with_norm=False):
        super().__init__()
        self.block = _Scope(in_features, out_features, with_norm)

    def forward(self, hidden_states):
        return self.block(hidden_states)


def _session(
    *,
    model=None,
    theoretical_commands=(),
    execution_commands=None,
    fused_map=None,
    bake_names=(),
    global_rotation=None,
):
    model = model or _Model()
    processor = SimpleNamespace(
        model=model,
        _lossless_rotate_commands=list(theoretical_commands),
        rotate_commands=list(theoretical_commands if execution_commands is None else execution_commands),
        _lossless_fused_map=dict(fused_map or {}),
        fused_map=dict(fused_map or {}),
        _lossless_bake_names=list(bake_names),
        bake_names=list(bake_names),
        _lossless_global_rotation=global_rotation,
    )
    request = BatchProcessRequest("block", model.block, [((torch.zeros(1, 2),), {})], None)
    return QuaRotLosslessCheckSession(processor, request)


def _record(args, output):
    return StructureIORecord("block", "block.linear", 0, (args,), {}, output)


def _align(session, reference_input, processed_input, reference_output=None, processed_output=None):
    target = next(target for target in session.targets if target.name == "block.linear")
    if reference_output is None:
        reference_output = torch.zeros_like(reference_input)
    if processed_output is None:
        processed_output = torch.zeros_like(reference_output)
    return session.align_structure_io(
        target,
        _record(reference_input, reference_output),
        _record(processed_input, processed_output),
    )


def test_right_rotation_uses_transpose_for_non_symmetric_orthogonal_matrix():
    command = RotateCommand("block.linear", R90, RotSide.RIGHT)
    session = _session(theoretical_commands=[command])
    reference_input = torch.tensor([[1.5, -0.25]])
    processed_input = reference_input @ R90

    reference, processed = _align(session, reference_input, processed_input)

    assert torch.allclose(reference.args[0], processed.args[0])


def test_left_rotation_restores_structure_output():
    command = RotateCommand("block.linear", R90, RotSide.LEFT)
    session = _session(theoretical_commands=[command])
    reference_output = torch.tensor([[0.75, -2.0]])
    processed_output = reference_output @ R90

    reference, processed = _align(
        session,
        torch.ones(1, 2),
        torch.ones(1, 2),
        reference_output,
        processed_output,
    )

    assert torch.allclose(reference.output, processed.output)


def test_multiple_right_and_left_actions_are_reversed_in_strict_reverse_order():
    commands = [
        RotateCommand("block.linear", R90, RotSide.RIGHT),
        RotateCommand("block.linear", REFLECT, RotSide.RIGHT),
        RotateCommand("block.linear", REFLECT, RotSide.LEFT),
        RotateCommand("block.linear", R90, RotSide.LEFT),
    ]
    session = _session(theoretical_commands=commands)
    reference_input = torch.tensor([[2.0, -1.0]])
    reference_output = torch.tensor([[0.25, 3.0]])
    processed_input = reference_input @ R90 @ REFLECT
    processed_output = reference_output @ REFLECT @ R90

    reference, processed = _align(
        session,
        reference_input,
        processed_input,
        reference_output,
        processed_output,
    )

    assert torch.allclose(reference.args[0], processed.args[0])
    assert torch.allclose(reference.output, processed.output)


@pytest.mark.parametrize(
    ("rotation", "expanded"),
    [
        ([R90, REFLECT], torch.block_diag(R90, REFLECT)),
        (R90, torch.block_diag(R90, R90)),
    ],
)
def test_split_and_repeated_block_rotation_follow_formal_dimension_rules(rotation, expanded):
    command = RotateCommand("block.linear", rotation, RotSide.RIGHT)
    session = _session(model=_Model(4, 2), theoretical_commands=[command])
    reference_input = torch.tensor([[1.0, 2.0, -1.0, 0.5]])
    processed_input = reference_input @ expanded

    reference, processed = _align(session, reference_input, processed_input)

    assert torch.allclose(reference.args[0], processed.args[0])


def test_rectangular_semi_orthogonal_right_rotation_uses_processed_dimension():
    rotation = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    command = RotateCommand("block.linear", rotation, RotSide.RIGHT)
    session = _session(model=_Model(3, 2), theoretical_commands=[command])
    reference_input = torch.tensor([[1.25, -0.75]])
    processed_input = reference_input @ rotation

    reference, processed = _align(session, reference_input, processed_input)

    assert processed.args[0].shape[-1] == 2
    assert torch.allclose(reference.args[0], processed.args[0])


def test_norm_fuse_restores_original_gamma_and_beta_input_space():
    model = _Model(with_norm=True)
    with torch.no_grad():
        model.block.norm.weight.copy_(torch.tensor([1.5, 0.75]))
        model.block.norm.bias.copy_(torch.tensor([0.25, -0.5]))
    session = _session(model=model, fused_map={"block.norm": "block.linear"})
    normalized_input = torch.tensor([[0.5, -1.25]])
    reference_input = normalized_input * model.block.norm.weight + model.block.norm.bias

    reference, processed = _align(session, reference_input, normalized_input)

    assert torch.allclose(reference.args[0], processed.args[0])


def test_bake_mean_aligns_both_outputs_to_zero_mean_common_space():
    session = _session(bake_names=["block.linear"])
    reference_output = torch.tensor([[1.0, 4.0]])
    processed_output = reference_output - reference_output.mean(dim=-1, keepdim=True)

    reference, processed = _align(
        session,
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        reference_output,
        processed_output,
    )

    assert torch.allclose(reference.output, processed.output)


def test_global_embedding_rotation_restores_request_data_but_leaves_incompatible_logits():
    session = _session(global_rotation=R90)
    reference_hidden = torch.tensor([[0.5, -2.0]])
    processed_hidden = reference_hidden @ R90
    restored = session.restore_request_datas([((processed_hidden,), {})])
    logits = torch.randn(1, 7)
    reference_logits, processed_logits = session.align_request_outputs(logits, logits.clone())

    assert torch.allclose(restored[0][0][0], reference_hidden)
    assert torch.equal(reference_logits, processed_logits)


def test_theoretical_command_still_exposes_missing_execution_as_mismatch():
    command = RotateCommand("block.linear", R90, RotSide.RIGHT)
    session = _session(theoretical_commands=[command], execution_commands=[])
    reference_input = torch.tensor([[1.0, 2.0]])

    reference, processed = _align(session, reference_input, reference_input.clone())

    assert not torch.allclose(reference.args[0], processed.args[0])
