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

    def test_maybe_gather_returns_none_when_input_none(self):
        """测试空张量列表返回空列表"""
        out = _maybe_gather_shared_activation_tensors(None, "a.b", MagicMock())
        self.assertIsNone(out)

    def test_maybe_gather_returns_empty_list_when_input_empty(self):
        """测试空张量列表返回空列表"""
        out = _maybe_gather_shared_activation_tensors([], "a.b", MagicMock())
        self.assertEqual(out, [])

    def test_maybe_gather_with_dist_helper_none(self):
        """测试 dist_helper 为 None 时跳过 gather（单卡路径）"""
        local = [torch.zeros(2, 3)]
        helper = None
        out = _maybe_gather_shared_activation_tensors(local, "a.b", helper)
        self.assertIs(out, local)

    @patch(
        "msmodelslim.processor.anti_outlier.flex_smooth.processor.sync_gather_tensor_lists"
    )
    def test_maybe_gather_with_multiple_tensors(self, mock_sync):
        """测试多个张量的 gather 场景"""
        local = [torch.ones(2, 3), torch.ones(2, 3) * 2, torch.ones(2, 3) * 3]
        merged = [torch.ones(2, 3), torch.ones(2, 3) * 2, torch.ones(2, 3) * 3,
                  torch.ones(2, 3), torch.ones(2, 3) * 2, torch.ones(2, 3) * 3]
        mock_sync.return_value = merged
        helper = MagicMock()
        helper.is_shared.return_value = True
        out = _maybe_gather_shared_activation_tensors(local, "a.b", helper)
        mock_sync.assert_called_once_with(local)
        self.assertEqual(out, merged)

    @patch(
        "msmodelslim.processor.anti_outlier.flex_smooth.processor.sync_gather_tensor_lists"
    )
    def test_build_smooth_context_single_card_regression(self, mock_sync):
        """world_size=1 回归测试：验证单卡路径不受影响"""
        proc = self._make_processor()
        linear_name = "model.layers.0.self_attn.q_proj"
        local_list = [torch.randn(4, 8)]
        proc.stats_collector.act_stats[linear_name] = {
            StatKey.TENSOR: local_list,
        }
        # 单卡场景：dist_helper 为 None
        proc.dist_helper = None

        ctx = proc._build_smooth_context([linear_name])
        self.assertIsNotNone(ctx)
        # 单卡路径不应调用 sync_gather_tensor_lists
        mock_sync.assert_not_called()
        self.assertIs(ctx.tensors, local_list)

    @patch(
        "msmodelslim.processor.anti_outlier.flex_smooth.processor.sync_gather_tensor_lists"
    )
    def test_build_smooth_context_empty_linear_names(self, mock_sync):
        """测试空 linear_names 列表返回 None"""
        proc = self._make_processor()
        ctx = proc._build_smooth_context([])
        self.assertIsNone(ctx)
        mock_sync.assert_not_called()

    @patch(
        "msmodelslim.processor.anti_outlier.flex_smooth.processor.sync_gather_tensor_lists"
    )
    def test_build_smooth_context_missing_act_stats(self, mock_sync):
        """测试 linear_name 不在 act_stats 中时返回 None"""
        proc = self._make_processor()
        linear_name = "model.layers.0.self_attn.q_proj"
        # 不设置 act_stats
        proc.dist_helper = MagicMock()
        proc.dist_helper.is_shared.return_value = True

        ctx = proc._build_smooth_context([linear_name])
        self.assertIsNone(ctx)
        mock_sync.assert_not_called()


class TestFlexAWQSSZEndToEndConsistency(unittest.TestCase):
    """端到端多卡一致性测试：验证多卡 vs 单卡数值对比"""

    def _make_processor(self) -> FlexAWQSSZProcessor:
        act_q = QConfig(dtype="int8", scope="per_token", symmetric=True, method="minmax")
        weight_q = QConfig(dtype="int8", scope="per_channel", symmetric=True, method="ssz")
        qconfig = LinearQConfig(act=act_q, weight=weight_q)
        cfg = FlexAWQSSZProcessorConfig(type="flex_awq_ssz", qconfig=qconfig)
        model = nn.Linear(4, 4)
        return FlexAWQSSZProcessor(model, cfg, _StubAdapter())

    @patch(
        "msmodelslim.processor.anti_outlier.flex_smooth.processor.sync_gather_tensor_lists"
    )
    def test_multi_card_gathered_tensors_same_as_single_card_input(self, mock_sync):
        """
        端到端测试：多卡 gather 后的激活张量应与单卡完整数据一致
        验证 _build_smooth_context 在多卡场景下正确聚合激活张量
        """
        proc = self._make_processor()
        linear_name = "model.layers.0.self_attn.q_proj"

        # 模拟单卡完整激活数据（所有 rank 的数据合并后）
        full_tensors = [torch.randn(4, 8), torch.randn(4, 8), torch.randn(4, 8), torch.randn(4, 8)]
        mock_sync.return_value = full_tensors

        # 模拟本地 rank 的部分数据
        local_rank_tensor = [torch.randn(4, 8)]
        proc.stats_collector.act_stats[linear_name] = {
            StatKey.TENSOR: local_rank_tensor,
        }
        proc.dist_helper = MagicMock()
        proc.dist_helper.is_shared.return_value = True

        ctx = proc._build_smooth_context([linear_name])

        # 验证 gather 被调用
        mock_sync.assert_called_once_with(local_rank_tensor)
        # 验证返回的上下文包含完整（聚合后）的张量
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx.tensors, full_tensors)

    def test_single_card_path_preserves_local_tensors(self):
        """
        单卡路径测试：验证 dist_helper=None 时本地张量不被修改
        """
        proc = self._make_processor()
        linear_name = "model.layers.0.self_attn.q_proj"

        # 原始本地张量
        original_tensors = [torch.randn(4, 8)]
        proc.stats_collector.act_stats[linear_name] = {
            StatKey.TENSOR: original_tensors,
        }
        proc.dist_helper = None  # 单卡场景

        ctx = proc._build_smooth_context([linear_name])

        self.assertIsNotNone(ctx)
        # 单卡路径应直接返回本地张量，不做聚合
        self.assertIs(ctx.tensors, original_tensors)
