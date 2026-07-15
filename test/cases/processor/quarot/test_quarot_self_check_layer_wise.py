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

import torch
from torch import nn

from msmodelslim.core.base.protocol import DataUnit, ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.model.deepseek_v3.model_adapter import DeepSeekV3ModelAdapter
from msmodelslim.processor.quarot.offline_quarot.quarot_interface import QuaRotInterface
from msmodelslim.processor.quarot.offline_quarot.self_check import (
    QuaRotSelfCheckProcessor,
    QuaRotSelfCheckProcessorConfig,
)
from msmodelslim.utils.exception import SchemaValidateError


class LazyStreamingBlock(nn.Module):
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

    def forward(self, hidden_states):
        return (self.o_proj(self.q_proj(hidden_states)),)


class LazyStreamingModel(nn.Module):
    def __init__(self, num_hidden_layers=2):
        super().__init__()
        self.config = Mock(
            vocab_size=32,
            hidden_size=4,
            num_hidden_layers=num_hidden_layers,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32, 4)
        self.model.layers = nn.ModuleList([LazyStreamingBlock()])
        self.model.norm = nn.Identity()
        self.lm_head = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            values = torch.arange(128, dtype=torch.float32).reshape(32, 4) / 128
            self.model.embed_tokens.weight.copy_(values)
            self.lm_head.weight.copy_(torch.eye(4))

    def forward(self, input_ids, attention_mask=None):
        hidden_states = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)[0]
        return hidden_states


class LazyStreamingQuaRotAdapter(QuaRotInterface):
    def __init__(self, model, *, omit_target=None):
        self.model = model
        self.config = model.config
        self.omit_target = omit_target
        self.rot = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )

    def get_ln_fuse_map(self):
        return {}, {}

    def get_bake_names(self):
        return [], []

    def get_rotate_map(self, block_size):
        pre_right = {} if self.omit_target == "model.embed_tokens" else {"model.embed_tokens": self.rot}
        left_rot = {}
        right_rot = {}
        for layer_idx in range(self.model.config.num_hidden_layers):
            q_name = f"model.layers.{layer_idx}.q_proj"
            o_name = f"model.layers.{layer_idx}.o_proj"
            if self.omit_target != q_name:
                right_rot[q_name] = self.rot
            if self.omit_target != o_name:
                left_rot[o_name] = self.rot
        mtp_embedding_name = f"model.layers.{self.model.config.num_hidden_layers - 1}.embed_tokens"
        if self.omit_target != mtp_embedding_name:
            right_rot[mtp_embedding_name] = self.rot
        if self.omit_target != "lm_head":
            right_rot["lm_head"] = self.rot
        return [self.RotatePair(left_rot={}, right_rot=pre_right)], [
            self.RotatePair(left_rot=left_rot, right_rot=right_rot)
        ]

    def handle_dataset(self, dataset, device=DeviceType.CPU):
        return []

    def init_model(self, device=DeviceType.CPU):
        return self.model

    def generate_model_visit(self, model):
        for name, layer in self.generate_decoder_layer(model):
            yield ProcessRequest(name, layer, (), {})

    generate_model_forward = DeepSeekV3ModelAdapter.generate_model_forward

    def generate_decoder_layer(self, model):
        for layer_idx in range(model.config.num_hidden_layers):
            layer = self._load_layer(model, layer_idx)
            yield f"model.layers.{layer_idx}", layer

    def mtp_preprocess(self, model, mtp_decoder, inputs, args, kwargs):
        hidden_states = args[0]
        logits = model.lm_head(model.model.norm(hidden_states))
        token_ids = logits[:, -1, :].argmax(dim=-1)
        hidden_states = hidden_states + mtp_decoder.embed_tokens(token_ids).unsqueeze(1)
        return (hidden_states,), kwargs

    def enable_kv_cache(self, model, need_kv_cache):
        return None

    @staticmethod
    def _load_layer(model, layer_idx):
        while len(model.model.layers) <= layer_idx:
            model.model.layers.append(LazyStreamingBlock())
        return model.model.layers[layer_idx]


class TestQuaRotSelfCheckLayerWiseLifecycle(unittest.TestCase):
    @staticmethod
    def run_layer_wise_processor(model, adapter, config):
        runner = LayerWiseRunner(adapter=adapter, offload_device="meta")
        processor_configs = [config]
        runner.preprocess_processor(processor_configs, model, device=DeviceType.CPU)
        data_recorder = DataUnit(None, None)
        process_units = runner.build_process_unit(
            processor_configs,
            model=model,
            adapter=adapter,
            data_recorder=data_recorder,
        )
        self_check_processor = next(
            unit.processor for unit in process_units if isinstance(unit.processor, QuaRotSelfCheckProcessor)
        )

        runner.generated_schedule(process_units, data_recorder)
        return self_check_processor

    def test_layer_wise_runner_checks_all_lazy_loaded_layers_without_false_mismatch(self):
        model = LazyStreamingModel()
        adapter = LazyStreamingQuaRotAdapter(model)
        processor = self.run_layer_wise_processor(
            model,
            adapter,
            QuaRotSelfCheckProcessorConfig(
                compare_targets=["model.layers.*.*_proj", "lm_head"],
                fail_on_missing=True,
                fail_on_mismatch=True,
                atol=0.0,
                rtol=0.0,
            ),
        )

        self.assertTrue(processor.result["passed"])
        self.assertEqual(processor.result["checked_targets"], 5)
        self.assertEqual(processor.result["unexecuted_targets"], [])
        self.assertEqual(
            processor.result["checked_target_names"],
            [
                "lm_head",
                "model.layers.0.o_proj",
                "model.layers.0.q_proj",
                "model.layers.1.o_proj",
                "model.layers.1.q_proj",
            ],
        )

    def test_layer_wise_runner_handles_single_mtp_layer(self):
        model = LazyStreamingModel(num_hidden_layers=1)
        adapter = LazyStreamingQuaRotAdapter(model)
        processor = self.run_layer_wise_processor(
            model,
            adapter,
            QuaRotSelfCheckProcessorConfig(
                compare_targets=["model.layers.*.*_proj", "lm_head"],
                fail_on_missing=True,
                fail_on_mismatch=True,
                atol=0.0,
                rtol=0.0,
            ),
        )

        self.assertTrue(processor.result["passed"])
        self.assertEqual(processor.result["checked_targets"], 3)
        self.assertEqual(processor._quarot_processor.rotate_commands, [])
        self.assertEqual(processor._quarot_processor.fused_map, {})

    def test_layer_wise_runner_reports_deleted_rotation_at_theoretical_target(self):
        model = LazyStreamingModel()
        adapter = LazyStreamingQuaRotAdapter(model, omit_target="model.layers.1.q_proj")
        processor = self.run_layer_wise_processor(
            model,
            adapter,
            QuaRotSelfCheckProcessorConfig(
                compare_targets=["model.layers.*.*_proj"],
                atol=0.0,
                rtol=0.0,
            ),
        )

        self.assertFalse(processor.result["passed"])
        self.assertEqual(processor.result["anomalies"][0]["target"], "model.layers.1.q_proj")
        self.assertEqual(processor.result["anomalies"][0]["reason"], "hidden_state_mismatch")

    def test_layer_wise_runner_reports_missing_global_input_rotation(self):
        model = LazyStreamingModel()
        adapter = LazyStreamingQuaRotAdapter(model, omit_target="model.embed_tokens")
        processor = self.run_layer_wise_processor(
            model,
            adapter,
            QuaRotSelfCheckProcessorConfig(
                compare_targets=["model.layers.*.*_proj"],
                atol=0.0,
                rtol=0.0,
            ),
        )

        self.assertFalse(processor.result["passed"])
        self.assertEqual(processor.result["anomalies"][0]["target"], "model.layers.0.q_proj")

    def test_layer_wise_runner_reports_missing_mtp_embedding_rotation(self):
        model = LazyStreamingModel()
        adapter = LazyStreamingQuaRotAdapter(model, omit_target="model.layers.1.embed_tokens")
        processor = self.run_layer_wise_processor(
            model,
            adapter,
            QuaRotSelfCheckProcessorConfig(
                compare_targets=["model.layers.*.*_proj"],
                atol=0.0,
                rtol=0.0,
            ),
        )

        self.assertFalse(processor.result["passed"])
        self.assertEqual(processor.result["anomalies"][0]["target"], "model.layers.1.q_proj")

    def test_layer_wise_runner_reports_deleted_last_output_rotation_at_lm_head(self):
        model = LazyStreamingModel()
        adapter = LazyStreamingQuaRotAdapter(model, omit_target="model.layers.1.o_proj")
        processor = self.run_layer_wise_processor(
            model,
            adapter,
            QuaRotSelfCheckProcessorConfig(
                compare_targets=["model.layers.*.*_proj", "lm_head"],
                atol=0.0,
                rtol=0.0,
            ),
        )

        self.assertFalse(processor.result["passed"])
        lm_head_anomaly = next(anomaly for anomaly in processor.result["anomalies"] if anomaly["target"] == "lm_head")
        self.assertEqual(lm_head_anomaly["reason"], "hidden_state_mismatch")

    def test_layer_wise_runner_rejects_scope_without_any_linear_target(self):
        model = LazyStreamingModel()
        adapter = LazyStreamingQuaRotAdapter(model)

        with self.assertRaises(SchemaValidateError):
            self.run_layer_wise_processor(
                model,
                adapter,
                QuaRotSelfCheckProcessorConfig(compare_targets=["missing.*"]),
            )


if __name__ == "__main__":
    unittest.main()
