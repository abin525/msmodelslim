#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
FlexAWQSSZProcessor：DP 下共享线性层激活张量多卡聚合（与 FlexSmoothQuant 一致语义）的单测。
"""

import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.processor.anti_outlier.common.smooth_components import StatKey
from msmodelslim.processor.anti_outlier.flex_smooth.processor import (
    FlexAWQSSZProcessor,
    FlexAWQSSZProcessorConfig,
    _maybe_gather_shared_activation_tensors,
)


class _StubAdapter:
    pass


class TestFlexAWQSSZMultiCard(unittest.TestCase):
    def _make_processor(self) -> FlexAWQSSZProcessor:
        act_q = QConfig(dtype="int8", scope="per_token", symmetric=True, method="minmax")
        weight_q = QConfig(dtype="int8", scope="per_channel", symmetric=True, method="ssz")
        qconfig = LinearQConfig(act=act_q, weight=weight_q)
        cfg = FlexAWQSSZProcessorConfig(type="flex_awq_ssz", qconfig=qconfig)
        model = nn.Linear(4, 4)
        return FlexAWQSSZProcessor(model, cfg, _StubAdapter())

    def test_support_distributed(self):
        proc = self._make_processor()
        self.assertTrue(proc.support_distributed())

    def test_maybe_gather_skips_when_not_shared(self):
        local = [torch.zeros(2, 3)]
        helper = MagicMock()
        helper.is_shared.return_value = False
        out = _maybe_gather_shared_activation_tensors(local, "a.b", helper)
        self.assertIs(out, local)
        helper.is_shared.assert_called_once_with("a.b")

    @patch(
        "msmodelslim.processor.anti_outlier.flex_smooth.processor.sync_gather_tensor_lists"
    )
    def test_maybe_gather_calls_sync_when_shared(self, mock_sync):
        local = [torch.ones(2, 3)]
        merged = [torch.ones(2, 3), torch.zeros(2, 3)]
        mock_sync.return_value = merged
        helper = MagicMock()
        helper.is_shared.return_value = True
        out = _maybe_gather_shared_activation_tensors(local, "a.b", helper)
        mock_sync.assert_called_once_with(local)
        self.assertEqual(out, merged)

    @patch(
        "msmodelslim.processor.anti_outlier.flex_smooth.processor.sync_gather_tensor_lists"
    )
    def test_build_smooth_context_gathers_for_shared_linear(self, mock_sync):
        proc = self._make_processor()
        linear_name = "model.layers.0.self_attn.q_proj"
        local_list = [torch.randn(4, 8)]
        proc.stats_collector.act_stats[linear_name] = {
            StatKey.TENSOR: local_list,
        }
        proc.dist_helper = MagicMock()
        proc.dist_helper.is_shared.return_value = True
        merged = [torch.randn(4, 8), torch.randn(4, 8)]
        mock_sync.return_value = merged

        ctx = proc._build_smooth_context([linear_name])
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx.tensors, merged)
        mock_sync.assert_called_once_with(local_list)

    @patch(
        "msmodelslim.processor.anti_outlier.flex_smooth.processor.sync_gather_tensor_lists"
    )
    def test_build_smooth_context_no_gather_when_local_only(self, mock_sync):
        proc = self._make_processor()
        linear_name = "model.layers.0.mlp.experts.0.gate_proj"
        local_list = [torch.randn(4, 8)]
        proc.stats_collector.act_stats[linear_name] = {
            StatKey.TENSOR: local_list,
        }
        proc.dist_helper = MagicMock()
        proc.dist_helper.is_shared.return_value = False

        ctx = proc._build_smooth_context([linear_name])
        self.assertIsNotNone(ctx)
        self.assertIs(ctx.tensors, local_list)
        mock_sync.assert_not_called()
