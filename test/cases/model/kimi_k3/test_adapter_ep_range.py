#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Verify IterSmooth expert mapping uses the same EP range helper as MoE construction."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from msmodelslim.model.common.utils import _get_expert_range


def _ffn_expert_sources(layer_idx: int, text_cfg) -> list:
    """Mirror of KimiK3ModelAdapter._ffn_subgraph_configs routed-expert loop."""
    prefix = f"language_model.model.layers.{layer_idx}"
    expert_start, expert_end = _get_expert_range(text_cfg)
    return [
        f"{prefix}.block_sparse_moe.experts.{expert}.w3"
        for expert in range(expert_start, expert_end)
    ]


class TestFfnSubgraphEpRange:
    def test_single_process_maps_all_experts(self):
        cfg = SimpleNamespace(num_experts=8)
        sources = _ffn_expert_sources(1, cfg)
        assert sources == [
            f"language_model.model.layers.1.block_sparse_moe.experts.{i}.w3" for i in range(8)
        ]

    def test_distributed_maps_local_experts_only(self):
        cfg = SimpleNamespace(num_experts=8)
        with patch("msmodelslim.model.common.utils.dist") as mock_dist:
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 4
            mock_dist.get_rank.return_value = 1  # [2, 4)
            sources = _ffn_expert_sources(1, cfg)
        assert sources == [
            "language_model.model.layers.1.block_sparse_moe.experts.2.w3",
            "language_model.model.layers.1.block_sparse_moe.experts.3.w3",
        ]

    def test_kimi_896_world8_rank0(self):
        cfg = SimpleNamespace(num_experts=896)
        with patch("msmodelslim.model.common.utils.dist") as mock_dist:
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 8
            mock_dist.get_rank.return_value = 0
            sources = _ffn_expert_sources(3, cfg)
        assert len(sources) == 112
        assert sources[0].endswith("experts.0.w3")
        assert sources[-1].endswith("experts.111.w3")
