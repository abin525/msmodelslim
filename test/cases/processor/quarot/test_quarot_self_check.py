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
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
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
    build_dummy_inputs,
    build_rotation_commands,
    check_models_hidden_states,
    check_quarot_hidden_states,
    collect_linear_hidden_states,
    compare_hidden_states,
    inverse_rotate_hidden_state,
    summarize_rotation_commands,
)
from msmodelslim.utils.exception import (
    SchemaValidateError,
    UnexpectedError,
    UnsupportedError,
)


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
        self.assertIsNone(QuaRotSelfCheckProcessorConfig().atol)
        self.assertIsNone(QuaRotSelfCheckProcessorConfig().rtol)

        QuaRotSelfCheckProcessorConfig(block_size=16)
        with self.assertRaises(SchemaValidateError):
            QuaRotSelfCheckProcessorConfig(block_size=3)
        with self.assertRaises(SchemaValidateError):
            QuaRotSelfCheckProcessorConfig(atol=-1.0)
        with self.assertRaises(SchemaValidateError):
            QuaRotSelfCheckProcessorConfig(dummy_sequence_length=0)

    def test_build_dummy_inputs_for_token_and_hidden_state_models(self):
        token_inputs = build_dummy_inputs(TinyDeepSeekModel(), batch_size=2, sequence_length=3)
        hidden_inputs = build_dummy_inputs(TinyModel(), batch_size=2, sequence_length=3)

        self.assertEqual(token_inputs["input_ids"].shape, (2, 3))
        self.assertEqual(token_inputs["attention_mask"].shape, (2, 3))
        self.assertEqual(hidden_inputs["hidden_states"].shape, (2, 3, 4))

    def test_processor_rejects_online_rotation(self):
        with self.assertRaises(UnsupportedError):
            QuaRotSelfCheckProcessor(
                TinyDeepSeekModel(),
                QuaRotSelfCheckProcessorConfig(online=True),
                TinyDeepSeekQuaRotAdapter(),
            )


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
        model = TinyDeepSeekModel()
        config = QuaRotSelfCheckProcessorConfig(
            expected_targets=[
                "model.layers.0.self_attn.q_a_proj",
                "model.layers.0.self_attn.missing_proj",
            ],
            compare_targets=["model.layers.0.self_attn.q_a_proj"],
        )
        processor = QuaRotSelfCheckProcessor(model, config, TinyDeepSeekQuaRotAdapter())
        ctx = LocalDictContext(enable_debug=True)

        with ContextManager(ctx):
            processor.pre_run()

        namespace = ctx[SELF_CHECK_CONTEXT_NAMESPACE]
        self.assertEqual(namespace.state["summary"]["total"], 4)
        self.assertEqual(
            namespace.state["missing_targets"],
            ["model.layers.0.self_attn.missing_proj"],
        )
        self.assertEqual(namespace.debug["commands"][0]["side"], "right")

    def test_processor_can_fail_on_missing_targets(self):
        model = TinyDeepSeekModel()
        original_embedding = torch.clone(model.model.embed_tokens.weight)
        config = QuaRotSelfCheckProcessorConfig(
            expected_targets=["model.layers.0.self_attn.missing_proj"],
            compare_targets=["model.layers.0.self_attn.q_a_proj"],
            fail_on_missing=True,
        )
        processor = QuaRotSelfCheckProcessor(model, config, TinyDeepSeekQuaRotAdapter())

        with self.assertRaises(SchemaValidateError):
            processor.pre_run()
        self.assertTrue(torch.equal(model.model.embed_tokens.weight, original_embedding))

    def test_processor_rejects_adapter_without_quarot_interface(self):
        with self.assertRaises(UnsupportedError):
            QuaRotSelfCheckProcessor(self.model, QuaRotSelfCheckProcessorConfig(), adapter=Mock())

    def test_processor_checks_hidden_states_with_config_tolerance(self):
        config = QuaRotSelfCheckProcessorConfig(atol=0.0, rtol=0.0)
        processor = QuaRotSelfCheckProcessor(self.model, config, self.adapter)
        reference = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)

        result = processor.check_hidden_states(
            {"model.layers.0.self_attn.q_a_proj": reference},
            {"model.layers.0.self_attn.q_a_proj": reference.clone()},
        )

        self.assertTrue(result["passed"])

    def test_processor_runs_dummy_forward_with_configured_compare_targets(self):
        config = QuaRotSelfCheckProcessorConfig(
            compare_targets=["model.layers.0.self_attn.q_a_proj"],
            atol=0.0,
            rtol=0.0,
        )
        processor = QuaRotSelfCheckProcessor(self.model, config, self.adapter)
        reference_model, rotated_model = build_tiny_models(torch.eye(4))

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

    def test_generic_comparator_supports_algorithm_specific_normalizer(self):
        target = "linear"
        reference = torch.tensor([[1.0, 2.0]])
        processed = reference * 2

        result = compare_hidden_states(
            {target: reference},
            {target: processed},
            output_normalizer=lambda _target, output: output / 2,
            atol=0.0,
            rtol=0.0,
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["checked_targets"], 1)

    def test_check_hidden_states_compares_unrotated_layer_directly(self):
        result = check_quarot_hidden_states(
            {"model.layers.0.self_attn.q_a_proj": self.hidden_state},
            {"model.layers.0.self_attn.q_a_proj": self.hidden_state},
            [],
        )

        self.assertTrue(result["passed"])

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

    def test_check_hidden_states_applies_duplicate_target_commands_in_reverse_order(
        self,
    ):
        first_rot = self.rot
        second_rot = torch.diag(torch.tensor([1.0, -1.0, 1.0, -1.0]))
        target = "model.layers.0.self_attn.q_a_proj"
        commands = [
            RotateCommand(target=target, rot=first_rot, side=RotSide.LEFT),
            RotateCommand(target=target, rot=second_rot, side=RotSide.LEFT),
        ]
        rotated = self.hidden_state.matmul(first_rot).matmul(second_rot)

        result = check_quarot_hidden_states(
            {target: self.hidden_state},
            {target: rotated},
            commands,
            atol=0.0,
            rtol=0.0,
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["checks"][0]["side"], ["left", "left"])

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
        reference_model.train()
        reference_model.model.layers[0].self_attn.q_a_proj.eval()
        result = collect_linear_hidden_states(
            reference_model,
            torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
            target_names=["model.layers.0.self_attn.q_a_proj"],
        )

        self.assertEqual(list(result), ["model.layers.0.self_attn.q_a_proj"])
        self.assertTrue(torch.allclose(result["model.layers.0.self_attn.q_a_proj"], self.hidden_state[:1]))
        self.assertTrue(reference_model.training)
        self.assertFalse(reference_model.model.layers[0].self_attn.q_a_proj.training)
        self.assertTrue(reference_model.model.layers[0].self_attn.o_proj.training)
        self.assertEqual(len(reference_model.model.layers[0].self_attn.q_a_proj._forward_hooks), 0)

    def test_check_models_hidden_states_reports_theoretical_anomaly_target(self):
        reference_model, rotated_model = build_tiny_models(self.rot)
        command = RotateCommand(
            target="model.layers.0.self_attn.q_a_proj",
            rot=torch.eye(4),
            side=RotSide.RIGHT,
        )
        dummy_logger = DummyLogger()

        with patch(
            "msmodelslim.processor.quarot.offline_quarot.hidden_state_check.get_logger",
            return_value=dummy_logger,
        ):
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

    def test_deepseek_command_list_does_not_claim_runtime_failure_without_execution_mismatch(
        self,
    ):
        target = "model.layers.0.self_attn.q_a_proj"
        reference_model, rotated_model = build_tiny_models(torch.eye(4))

        result = check_models_hidden_states(
            reference_model,
            rotated_model,
            torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
            [],
            compare_targets=[target],
        )

        self.assertTrue(result["passed"])

    def test_deepseek_limited_compare_scope_ignores_out_of_scope_target(self):
        commands = build_deepseek_tiny_commands()
        compare_target = "model.layers.0.self_attn.q_a_proj"
        q_command = next(
            command for command in commands if command.target == compare_target and command.side == RotSide.RIGHT
        )
        reference_model, rotated_model = build_tiny_models(torch.eye(4))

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


class TinyDeepSeekAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_a_proj = nn.Linear(32, 32, bias=False)
        self.q_b_proj = nn.Linear(32, 32, bias=False)

    def forward(self, hidden_states):
        return self.q_b_proj(self.q_a_proj(hidden_states))


class TinyDeepSeekLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = TinyDeepSeekAttention()

    def forward(self, hidden_states):
        return self.self_attn(hidden_states)


class TinyDeepSeekBody(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(64, 32)
        self.layers = nn.ModuleList([TinyDeepSeekLayer()])

    def forward(self, input_ids):
        return self.layers[0](self.embed_tokens(input_ids))


class TinyDeepSeekModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyDeepSeekBody()
        self.config = Mock(vocab_size=64, hidden_size=32)

        with torch.no_grad():
            self.model.embed_tokens.weight.copy_(torch.arange(2048, dtype=torch.float32).reshape(64, 32) / 2048)
            self.model.layers[0].self_attn.q_a_proj.weight.copy_(torch.eye(32))
            self.model.layers[0].self_attn.q_b_proj.weight.copy_(torch.eye(32))

    def forward(self, input_ids, attention_mask=None):
        return self.model(input_ids)


class ConditionalLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.active = nn.Linear(4, 4, bias=False)
        self.inactive = nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states):
        return self.active(hidden_states)


class NoOpQuaRotAdapter(QuaRotInterface):
    def get_ln_fuse_map(self):
        return {}, {}

    def get_bake_names(self):
        return [], []

    def get_rotate_map(self, block_size):
        return [], []


class TinyDeepSeekQuaRotAdapter(QuaRotInterface):
    def __init__(
        self,
        *,
        omit_embedding_right=False,
        omit_q_a_right=False,
        omit_q_a_left=False,
        omit_q_b_right=False,
    ):
        self.omit_embedding_right = omit_embedding_right
        self.omit_q_a_right = omit_q_a_right
        self.omit_q_a_left = omit_q_a_left
        self.omit_q_b_right = omit_q_b_right
        self.config = Mock(
            num_hidden_layers=1,
            first_k_dense_replace=1,
            n_routed_experts=0,
            hidden_size=32,
            q_lora_rank=32,
            v_head_dim=32,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
        )

    def get_ln_fuse_map(self):
        return {}, {}

    def get_bake_names(self):
        return [], []

    def get_rotate_map(self, block_size):
        pre_run, rotate_pairs, _ = get_rotate_map(
            self.config,
            block_size,
            num_hidden_layers=1,
        )
        model_rot = rotate_pairs["rot"]
        lora_rot = rotate_pairs["rot_b_proj"]
        filtered_pre_right = {}
        if not self.omit_embedding_right:
            filtered_pre_right["model.embed_tokens"] = pre_run.right_rot["model.embed_tokens"]
        filtered_pre_run = self.RotatePair(left_rot={}, right_rot=filtered_pre_right)
        filtered_model_right = {}
        if not self.omit_q_a_right:
            filtered_model_right["model.layers.0.self_attn.q_a_proj"] = model_rot.right_rot[
                "model.layers.0.self_attn.q_a_proj"
            ]
        filtered_model_rot = self.RotatePair(
            left_rot={},
            right_rot=filtered_model_right,
        )
        filtered_lora_left = {}
        if not self.omit_q_a_left:
            filtered_lora_left["model.layers.0.self_attn.q_a_proj"] = lora_rot.left_rot[
                "model.layers.0.self_attn.q_a_proj"
            ]
        filtered_lora_right = {}
        if not self.omit_q_b_right:
            filtered_lora_right["model.layers.0.self_attn.q_b_proj"] = lora_rot.right_rot[
                "model.layers.0.self_attn.q_b_proj"
            ]
        filtered_lora_rot = self.RotatePair(
            left_rot=filtered_lora_left,
            right_rot=filtered_lora_right,
        )
        return [filtered_pre_run], [filtered_model_rot, filtered_lora_rot]


def run_data_free_processor(processor, model):
    request = BatchProcessRequest(name="", module=model, datas=[((), {})], outputs=None)
    processor.pre_run()
    processor.preprocess(request)
    processor.process(request)
    processor.postprocess(request)
    processor.post_run()


class TestQuaRotSelfCheckLifecycle(unittest.TestCase):
    def test_right_rotation_does_not_inverse_transform_linear_output(self):
        target = "linear"
        hidden_state = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        command = RotateCommand(target=target, rot=torch.flip(torch.eye(4), dims=[0]), side=RotSide.RIGHT)

        result = check_quarot_hidden_states(
            {target: hidden_state},
            {target: hidden_state.clone()},
            [command],
            atol=0.0,
            rtol=0.0,
        )

        self.assertTrue(result["passed"])

    def test_processor_wraps_real_quarot_and_runs_automatic_dummy_check(self):
        model = TinyDeepSeekModel()
        adapter = TinyDeepSeekQuaRotAdapter()
        config = QuaRotSelfCheckProcessorConfig(
            compare_targets=["model.layers.0.self_attn.*"],
            atol=1e-6,
            rtol=1e-6,
        )
        processor = QuaRotSelfCheckProcessor(model, config, adapter)
        dummy_inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
        reference_output = model(**dummy_inputs).detach().clone()

        with patch.object(adapter, "get_rotate_map", wraps=adapter.get_rotate_map) as get_rotate_map_mock:
            run_data_free_processor(processor, model)

        self.assertTrue(processor.result["passed"])
        self.assertEqual(processor.result["checked_targets"], 2)
        self.assertEqual(get_rotate_map_mock.call_count, 1)
        self.assertTrue(torch.allclose(model(**dummy_inputs), reference_output, atol=1e-6, rtol=1e-6))

    def test_deepseek_missing_right_rotation_reports_theoretical_structure(self):
        model = TinyDeepSeekModel()
        adapter = TinyDeepSeekQuaRotAdapter(omit_q_b_right=True)
        config = QuaRotSelfCheckProcessorConfig(
            compare_targets=["model.layers.0.self_attn.*"],
            atol=1e-6,
            rtol=1e-6,
        )
        processor = QuaRotSelfCheckProcessor(model, config, adapter)

        run_data_free_processor(processor, model)

        self.assertFalse(processor.result["passed"])
        self.assertEqual(
            processor.result["anomalies"][0]["target"],
            "model.layers.0.self_attn.q_b_proj",
        )
        self.assertEqual(processor.result["anomalies"][0]["reason"], "hidden_state_mismatch")

    def test_deepseek_deleted_rotation_reports_theoretical_first_mismatch(self):
        cases = [
            ({"omit_embedding_right": True}, "model.layers.0.self_attn.q_a_proj"),
            ({"omit_q_a_right": True}, "model.layers.0.self_attn.q_a_proj"),
            ({"omit_q_a_left": True}, "model.layers.0.self_attn.q_b_proj"),
            ({"omit_q_b_right": True}, "model.layers.0.self_attn.q_b_proj"),
        ]
        for adapter_options, expected_target in cases:
            with self.subTest(adapter_options=adapter_options):
                model = TinyDeepSeekModel()
                processor = QuaRotSelfCheckProcessor(
                    model,
                    QuaRotSelfCheckProcessorConfig(
                        compare_targets=["model.layers.0.self_attn.*"],
                        atol=1e-6,
                        rtol=1e-6,
                    ),
                    TinyDeepSeekQuaRotAdapter(**adapter_options),
                )

                run_data_free_processor(processor, model)

                self.assertFalse(processor.result["passed"])
                self.assertEqual(processor.result["anomalies"][0]["target"], expected_target)

    def test_dtype_aware_tolerance_accepts_valid_bfloat16_rotation(self):
        model = TinyDeepSeekModel().to(torch.bfloat16)
        processor = QuaRotSelfCheckProcessor(
            model,
            QuaRotSelfCheckProcessorConfig(compare_targets=["model.layers.0.self_attn.*"]),
            TinyDeepSeekQuaRotAdapter(),
        )

        run_data_free_processor(processor, model)

        expected_tolerance = 2 * torch.finfo(torch.bfloat16).eps
        self.assertTrue(processor.result["passed"])
        self.assertEqual(processor.result["atol"], expected_tolerance)
        self.assertEqual(processor.result["rtol"], expected_tolerance)
        self.assertGreater(max(check["max_abs_diff"] for check in processor.result["checks"]), 1e-5)

    def test_dtype_aware_tolerance_still_reports_bfloat16_missing_rotation(self):
        model = TinyDeepSeekModel().to(torch.bfloat16)
        processor = QuaRotSelfCheckProcessor(
            model,
            QuaRotSelfCheckProcessorConfig(compare_targets=["model.layers.0.self_attn.*"]),
            TinyDeepSeekQuaRotAdapter(omit_q_b_right=True),
        )

        run_data_free_processor(processor, model)

        self.assertFalse(processor.result["passed"])
        self.assertEqual(
            processor.result["anomalies"][0]["target"],
            "model.layers.0.self_attn.q_b_proj",
        )
        self.assertGreater(processor.result["anomalies"][0]["max_abs_diff"], processor.result["atol"])

    def test_processor_records_result_in_context(self):
        model = TinyDeepSeekModel()
        processor = QuaRotSelfCheckProcessor(
            model,
            QuaRotSelfCheckProcessorConfig(compare_targets=["model.layers.0.self_attn.*"]),
            TinyDeepSeekQuaRotAdapter(),
        )
        context = LocalDictContext(enable_debug=True)

        with ContextManager(context):
            run_data_free_processor(processor, model)

        namespace = context[SELF_CHECK_CONTEXT_NAMESPACE]
        self.assertTrue(namespace.state["result"]["passed"])
        self.assertEqual(namespace.state["compare_targets"], processor.target_names)
        self.assertGreater(len(namespace.debug["commands"]), 0)

    def test_fail_on_mismatch_raises_after_result_is_available(self):
        model = TinyDeepSeekModel()
        processor = QuaRotSelfCheckProcessor(
            model,
            QuaRotSelfCheckProcessorConfig(
                compare_targets=["model.layers.0.self_attn.*"],
                fail_on_mismatch=True,
            ),
            TinyDeepSeekQuaRotAdapter(omit_q_b_right=True),
        )

        with self.assertRaises(UnexpectedError):
            run_data_free_processor(processor, model)

        self.assertIsNotNone(processor.result)
        self.assertFalse(processor.result["passed"])

    def test_repeated_linear_invocations_are_compared_individually(self):
        target = "shared_linear"
        reference = [torch.zeros(1, 4), torch.ones(1, 4)]
        rotated = [reference[0].clone(), reference[1] + 1.0]

        result = check_quarot_hidden_states(
            {target: reference},
            {target: rotated},
            [],
            atol=0.0,
            rtol=0.0,
        )

        self.assertEqual(result["checked"], 2)
        self.assertFalse(result["passed"])
        self.assertEqual(result["anomalies"][0]["invocation"], 1)

    def test_unexecuted_glob_target_is_reported_instead_of_silently_dropped(self):
        model = ConditionalLinearModel()
        processor = QuaRotSelfCheckProcessor(
            model,
            QuaRotSelfCheckProcessorConfig(compare_targets=["*"], atol=0.0, rtol=0.0),
            NoOpQuaRotAdapter(),
        )

        run_data_free_processor(processor, model)

        self.assertFalse(processor.result["passed"])
        self.assertEqual(processor.result["checked_targets"], 1)
        self.assertEqual(processor.result["unexecuted_targets"], ["inactive"])
        self.assertEqual(processor.result["anomalies"][0]["target"], "inactive")
        self.assertEqual(processor.result["anomalies"][0]["reason"], "missing_reference_hidden_state")


if __name__ == "__main__":
    unittest.main()
