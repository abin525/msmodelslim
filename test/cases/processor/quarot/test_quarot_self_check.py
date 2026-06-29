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

import unittest
from unittest.mock import Mock
from unittest.mock import patch

import torch
import torch.nn as nn

from msmodelslim.core.context import ContextManager, LocalDictContext
from msmodelslim.model.deepseek_v3.quarot import get_rotate_map
from msmodelslim.processor.quarot.offline_quarot.quarot_interface import (
    QuaRotInterface,
    RotSide,
    RotateCommand,
    get_rotate_command,
)
from msmodelslim.processor.quarot.offline_quarot.self_check import (
    SELF_CHECK_CONTEXT_NAMESPACE,
    QuaRotSelfCheckProcessor,
    QuaRotSelfCheckProcessorConfig,
    build_rotation_commands,
    check_models_hidden_states,
    check_quarot_hidden_states,
    collect_linear_hidden_states,
    inverse_rotate_hidden_state,
    summarize_rotation_commands,
)
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError


class MockQuaRotAdapter(QuaRotInterface):
    def __init__(self):
        self.rot = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )
        self.split_rot = [
            torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32),
            torch.eye(2, dtype=torch.float32),
        ]

    def get_ln_fuse_map(self):
        return {}, {}

    def get_bake_names(self):
        return [], []

    def get_rotate_map(self, block_size: int):
        pre_run = self.RotatePair(left_rot={}, right_rot={"model.embed_tokens": self.rot})
        pairs = [
            self.RotatePair(
                left_rot={"model.layers.0.self_attn.o_proj": self.rot},
                right_rot={
                    "model.layers.0.self_attn.q_a_proj": self.rot,
                    "model.layers.0.self_attn.kv_b_proj": self.split_rot,
                },
            )
        ]
        return [pre_run], pairs


class TinySelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_a_proj = nn.Linear(4, 4, bias=False)
        self.o_proj = nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states):
        return self.q_a_proj(hidden_states) + self.o_proj(hidden_states)


class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = TinySelfAttention()

    def forward(self, hidden_states):
        return self.self_attn(hidden_states)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyLayer()])

    def forward(self, hidden_states):
        return self.model.layers[0](hidden_states)


class DummyLogger:
    def __init__(self):
        self.warnings = []
        self.infos = []

    def warning(self, *args):
        self.warnings.append(args)

    def info(self, *args):
        self.infos.append(args)


def build_tiny_models(rot):
    reference_model = TinyModel()
    rotated_model = TinyModel()

    with torch.no_grad():
        reference_model.model.layers[0].self_attn.q_a_proj.weight.copy_(torch.eye(4))
        reference_model.model.layers[0].self_attn.o_proj.weight.copy_(torch.eye(4))
        rotated_model.model.layers[0].self_attn.q_a_proj.weight.copy_(rot)
        rotated_model.model.layers[0].self_attn.o_proj.weight.copy_(rot.transpose(-1, -2))

    return reference_model, rotated_model


def build_deepseek_tiny_commands():
    config = Mock()
    config.num_hidden_layers = 1
    config.first_k_dense_replace = 1
    config.n_routed_experts = 0
    config.hidden_size = 4
    config.q_lora_rank = 4
    config.v_head_dim = 4
    config.kv_lora_rank = 4
    config.qk_nope_head_dim = 2
    config.qk_rope_head_dim = 2

    pre_run, rot_pairs, _ = get_rotate_map(config, block_size=-1, num_hidden_layers=1)
    commands = []
    for rotate_pair in [pre_run] + list(rot_pairs.values()):
        commands.extend(get_rotate_command(rotate_pair))
    return commands


class TestQuaRotSelfCheckProcessorConfig(unittest.TestCase):
    def test_config_validation(self):
        config = QuaRotSelfCheckProcessorConfig(block_size=-1, atol=0.0, rtol=0.0)
        self.assertEqual(config.type, "quarot_self_check")

        QuaRotSelfCheckProcessorConfig(block_size=16)
        with self.assertRaises(SchemaValidateError):
            QuaRotSelfCheckProcessorConfig(block_size=3)
        with self.assertRaises(SchemaValidateError):
            QuaRotSelfCheckProcessorConfig(atol=-1.0)


class TestQuaRotSelfCheckProcessor(unittest.TestCase):
    def setUp(self):
        self.model = nn.Module()
        self.adapter = MockQuaRotAdapter()

    def test_build_rotation_commands_and_summary(self):
        commands = build_rotation_commands(self.adapter, block_size=-1)
        summary = summarize_rotation_commands(commands)

        self.assertEqual(summary["total"], 4)
        self.assertEqual(summary["left"], 1)
        self.assertEqual(summary["right"], 3)
        self.assertIn("model.layers.0.self_attn.q_a_proj", summary["targets"])
        self.assertIn("model.layers.0.self_attn.o_proj", summary["targets"])

    def test_processor_records_missing_targets(self):
        config = QuaRotSelfCheckProcessorConfig(
            expected_targets=[
                "model.layers.0.self_attn.q_a_proj",
                "model.layers.0.self_attn.missing_proj",
            ]
        )
        processor = QuaRotSelfCheckProcessor(self.model, config, self.adapter)
        ctx = LocalDictContext(enable_debug=True)

        with ContextManager(ctx):
            processor.pre_run()

        namespace = ctx[SELF_CHECK_CONTEXT_NAMESPACE]
        self.assertEqual(namespace.state["summary"]["total"], 4)
        self.assertEqual(namespace.state["missing_targets"], ["model.layers.0.self_attn.missing_proj"])
        self.assertEqual(namespace.debug["commands"][0]["side"], "right")

    def test_processor_can_fail_on_missing_targets(self):
        config = QuaRotSelfCheckProcessorConfig(
            expected_targets=["model.layers.0.self_attn.missing_proj"],
            fail_on_missing=True,
        )
        processor = QuaRotSelfCheckProcessor(self.model, config, self.adapter)

        with self.assertRaises(SchemaValidateError):
            processor.pre_run()

    def test_processor_rejects_adapter_without_quarot_interface(self):
        with self.assertRaises(UnsupportedError):
            QuaRotSelfCheckProcessor(self.model, QuaRotSelfCheckProcessorConfig(), adapter=Mock())

    def test_processor_checks_hidden_states_with_config_tolerance(self):
        config = QuaRotSelfCheckProcessorConfig(atol=0.0, rtol=0.0)
        processor = QuaRotSelfCheckProcessor(self.model, config, self.adapter)
        reference = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
        rotated = reference.matmul(self.adapter.rot.transpose(-1, -2))

        result = processor.check_hidden_states(
            {"model.layers.0.self_attn.q_a_proj": reference},
            {"model.layers.0.self_attn.q_a_proj": rotated},
        )

        self.assertTrue(result["passed"])

    def test_processor_runs_dummy_forward_with_configured_compare_targets(self):
        config = QuaRotSelfCheckProcessorConfig(
            compare_targets=["model.layers.0.self_attn.q_a_proj"],
            atol=0.0,
            rtol=0.0,
        )
        processor = QuaRotSelfCheckProcessor(self.model, config, self.adapter)
        reference_model, rotated_model = build_tiny_models(self.adapter.rot)

        result = processor.check_models_hidden_states(
            reference_model,
            rotated_model,
            torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["checks"][0]["target"], "model.layers.0.self_attn.q_a_proj")


class TestQuaRotHiddenStateCheck(unittest.TestCase):
    def setUp(self):
        self.rot = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )
        self.hidden_state = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
            dtype=torch.float32,
        )

    def test_inverse_right_rotation_recovers_hidden_state(self):
        rotated = self.hidden_state.matmul(self.rot.transpose(-1, -2))
        recovered = inverse_rotate_hidden_state(rotated, self.rot, RotSide.RIGHT)

        self.assertTrue(torch.allclose(recovered, self.hidden_state))

    def test_inverse_split_left_rotation_recovers_hidden_state(self):
        rotations = [
            torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32),
            torch.eye(2, dtype=torch.float32),
        ]
        rotated_chunks = [
            self.hidden_state[..., :2].matmul(rotations[0]),
            self.hidden_state[..., 2:].matmul(rotations[1]),
        ]
        rotated = torch.cat(rotated_chunks, dim=-1)
        recovered = inverse_rotate_hidden_state(rotated, rotations, RotSide.LEFT)

        self.assertTrue(torch.allclose(recovered, self.hidden_state))

    def test_inverse_left_rotation_uses_rotation_input_columns(self):
        rot = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        )
        rotated = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
        recovered = inverse_rotate_hidden_state(rotated, rot, RotSide.LEFT)

        self.assertTrue(torch.allclose(recovered, rotated.matmul(rot.transpose(-1, -2))))

    def test_inverse_split_left_rotation_uses_rotation_input_columns(self):
        rotations = [
            torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
            torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32),
        ]
        rotated = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=torch.float32)
        expected = torch.cat(
            [
                rotated[..., :2].matmul(rotations[0].transpose(-1, -2)),
                rotated[..., 2:].matmul(rotations[1].transpose(-1, -2)),
            ],
            dim=-1,
        )
        recovered = inverse_rotate_hidden_state(rotated, rotations, RotSide.LEFT)

        self.assertTrue(torch.allclose(recovered, expected))

    def test_check_hidden_states_reports_missing_rotation(self):
        result = check_quarot_hidden_states(
            {"model.layers.0.self_attn.q_a_proj": self.hidden_state},
            {"model.layers.0.self_attn.q_a_proj": self.hidden_state},
            [],
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["anomalies"][0]["reason"], "missing_rotation")

    def test_check_hidden_states_reports_mismatch(self):
        command = RotateCommand(
            target="model.layers.0.self_attn.q_a_proj",
            rot=self.rot,
            side=RotSide.RIGHT,
        )
        rotated = self.hidden_state.matmul(self.rot.transpose(-1, -2)) + 1.0
        result = check_quarot_hidden_states(
            {"model.layers.0.self_attn.q_a_proj": self.hidden_state},
            {"model.layers.0.self_attn.q_a_proj": rotated},
            [command],
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["anomalies"][0]["reason"], "hidden_state_mismatch")

    def test_check_hidden_states_applies_duplicate_target_commands_in_reverse_order(self):
        first_rot = self.rot
        second_rot = torch.diag(torch.tensor([1.0, -1.0, 1.0, -1.0]))
        target = "model.layers.0.self_attn.q_a_proj"
        commands = [
            RotateCommand(target=target, rot=first_rot, side=RotSide.RIGHT),
            RotateCommand(target=target, rot=second_rot, side=RotSide.RIGHT),
        ]
        rotated = self.hidden_state.matmul(first_rot.transpose(-1, -2)).matmul(second_rot.transpose(-1, -2))

        result = check_quarot_hidden_states(
            {target: self.hidden_state},
            {target: rotated},
            commands,
            atol=0.0,
            rtol=0.0,
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["checks"][0]["side"], ["right", "right"])

    def test_check_models_hidden_states_reports_missing_configured_target(self):
        reference_model, rotated_model = build_tiny_models(self.rot)
        command = RotateCommand(
            target="model.layers.0.self_attn.missing_proj",
            rot=self.rot,
            side=RotSide.RIGHT,
        )

        result = check_models_hidden_states(
            reference_model,
            rotated_model,
            torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
            [command],
            compare_targets=["model.layers.0.self_attn.missing_proj"],
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["checked"], 0)
        self.assertEqual(result["anomalies"][0]["target"], "model.layers.0.self_attn.missing_proj")
        self.assertEqual(result["anomalies"][0]["reason"], "missing_reference_hidden_state")

    def test_collect_linear_hidden_states_runs_dummy_forward_and_filters_targets(self):
        reference_model, _ = build_tiny_models(self.rot)
        result = collect_linear_hidden_states(
            reference_model,
            torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
            target_names=["model.layers.0.self_attn.q_a_proj"],
        )

        self.assertEqual(list(result), ["model.layers.0.self_attn.q_a_proj"])
        self.assertTrue(torch.allclose(result["model.layers.0.self_attn.q_a_proj"], self.hidden_state[:1]))

    def test_check_models_hidden_states_reports_theoretical_anomaly_target(self):
        reference_model, rotated_model = build_tiny_models(self.rot)
        command = RotateCommand(
            target="model.layers.0.self_attn.q_a_proj",
            rot=torch.eye(4),
            side=RotSide.RIGHT,
        )
        dummy_logger = DummyLogger()

        with patch("msmodelslim.processor.quarot.offline_quarot.self_check.get_logger", return_value=dummy_logger):
            result = check_models_hidden_states(
                reference_model,
                rotated_model,
                torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
                [command],
                compare_targets=["model.layers.0.self_attn.q_a_proj"],
                atol=0.0,
                rtol=0.0,
            )

        self.assertFalse(result["passed"])
        self.assertEqual(result["anomalies"][0]["target"], "model.layers.0.self_attn.q_a_proj")
        self.assertEqual(result["anomalies"][0]["reason"], "hidden_state_mismatch")
        self.assertEqual(dummy_logger.warnings[0][1], "model.layers.0.self_attn.q_a_proj")


class TestDeepSeekQuaRotSelfCheckTargets(unittest.TestCase):
    def test_deepseek_rotate_map_can_be_summarized_for_self_check(self):
        config = Mock()
        config.num_hidden_layers = 1
        config.first_k_dense_replace = 1
        config.n_routed_experts = 0
        config.hidden_size = 4
        config.q_lora_rank = 4
        config.v_head_dim = 4
        config.kv_lora_rank = 4
        config.qk_nope_head_dim = 2
        config.qk_rope_head_dim = 2

        pre_run, rot_pairs, _ = get_rotate_map(config, block_size=-1, num_hidden_layers=1)
        commands = []
        for rotate_pair in [pre_run] + list(rot_pairs.values()):
            commands.extend(get_rotate_command(rotate_pair))
        summary = summarize_rotation_commands(commands)

        self.assertIn("model.layers.0.self_attn.q_a_proj", summary["targets"])
        self.assertIn("model.layers.0.self_attn.o_proj", summary["targets"])
        self.assertIn("model.layers.0.self_attn.kv_b_proj", summary["targets"])

    def test_deepseek_missing_quarot_config_reports_theoretical_target(self):
        commands = build_deepseek_tiny_commands()
        target = "model.layers.0.self_attn.q_a_proj"
        commands_without_target = [command for command in commands if command.target != target]
        reference_model, rotated_model = build_tiny_models(torch.eye(4))
        dummy_logger = DummyLogger()

        with patch("msmodelslim.processor.quarot.offline_quarot.self_check.get_logger", return_value=dummy_logger):
            result = check_models_hidden_states(
                reference_model,
                rotated_model,
                torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
                commands_without_target,
                compare_targets=[target],
            )

        self.assertFalse(result["passed"])
        self.assertEqual(result["anomalies"], [{"target": target, "reason": "missing_rotation"}])
        self.assertEqual(dummy_logger.warnings[0][1], target)
        self.assertEqual(dummy_logger.warnings[0][2], "missing_rotation")

    def test_deepseek_limited_compare_scope_ignores_out_of_scope_target(self):
        commands = build_deepseek_tiny_commands()
        compare_target = "model.layers.0.self_attn.q_a_proj"
        q_command = next(
            command for command in commands if command.target == compare_target and command.side == RotSide.RIGHT
        )
        reference_model, rotated_model = build_tiny_models(q_command.rot)

        result = check_models_hidden_states(
            reference_model,
            rotated_model,
            torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
            [q_command],
            compare_targets=[compare_target],
            atol=0.0,
            rtol=0.0,
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["checks"][0]["target"], compare_target)


if __name__ == "__main__":
    unittest.main()
