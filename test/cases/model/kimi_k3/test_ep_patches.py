#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Accuracy tests for Kimi-K3 Expert Parallelism helpers / patches."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from msmodelslim.model.common.utils import _get_expert_range
from msmodelslim.model.kimi_k3.ep_patches import (
    count_local_experts,
    moe_infer_local_experts,
    resolve_expert_ep_range,
)
from msmodelslim.utils.exception import SchemaValidateError


class _TinyExpert(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.fc = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _reference_moe_infer_sort(
    experts: nn.ModuleList,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weight: torch.Tensor,
) -> torch.Tensor:
    """Mirror of upstream Kimi ``moe_infer`` (full ModuleList, ep_rank=0)."""
    cnts = topk_ids.new_zeros((topk_ids.shape[0], len(experts)))
    cnts.scatter_(1, topk_ids, 1)
    tokens_per_expert = cnts.sum(dim=0)
    idxs = topk_ids.view(-1).argsort()
    sorted_tokens = x[idxs // topk_ids.shape[1]]
    tokens_per_expert = tokens_per_expert.cpu().numpy()

    outputs = []
    start_idx = 0
    for i, num_tokens in enumerate(tokens_per_expert):
        end_idx = start_idx + int(num_tokens)
        if num_tokens == 0:
            continue
        expert = experts[i]
        tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
        outputs.append(expert(tokens_for_this_expert))
        start_idx = end_idx

    outs = torch.cat(outputs, dim=0) if outputs else sorted_tokens.new_empty(0)
    new_x = torch.empty_like(outs)
    new_x[idxs] = outs
    return (
        new_x.view(*topk_ids.shape, -1)
        .type(topk_weight.dtype)
        .mul_(topk_weight.unsqueeze(dim=-1))
        .sum(dim=1)
        .type(new_x.dtype)
    )


class TestResolveExpertEpRange:
    def test_single_process_full_range(self):
        ep_size, ep_rank, start, end = resolve_expert_ep_range(896)
        assert (ep_size, ep_rank, start, end) == (1, 0, 0, 896)

    def test_kimi_896_on_8_ranks(self):
        with patch("msmodelslim.model.kimi_k3.ep_patches.dist") as mock_dist:
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 8
            ranges = []
            for rank in range(8):
                mock_dist.get_rank.return_value = rank
                ranges.append(resolve_expert_ep_range(896)[2:])
            assert ranges == [(r * 112, (r + 1) * 112) for r in range(8)]
            # Contiguous, disjoint, cover all
            flat = [i for s, e in ranges for i in range(s, e)]
            assert flat == list(range(896))

    def test_not_divisible_raises(self):
        with patch("msmodelslim.model.kimi_k3.ep_patches.dist") as mock_dist:
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 3
            mock_dist.get_rank.return_value = 0
            with pytest.raises(SchemaValidateError):
                resolve_expert_ep_range(896)


class TestGetExpertRangeAdapterHelper:
    def test_matches_ep_helper_for_text_config(self):
        cfg = SimpleNamespace(num_experts=896)
        with patch("msmodelslim.model.common.utils.dist") as mock_dist:
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 4
            mock_dist.get_rank.return_value = 2
            start, end = _get_expert_range(cfg)
            assert (start, end) == (448, 672)


class TestMoeInferLocalExpertsAccuracy:
    def setup_method(self):
        torch.manual_seed(0)
        self.hidden = 16
        self.num_experts = 4
        self.top_k = 2
        self.tokens = 12
        self.experts = nn.ModuleList([_TinyExpert(self.hidden) for _ in range(self.num_experts)])
        self.x = torch.randn(self.tokens, self.hidden)
        # Ensure every expert is selected at least once for a strong check.
        self.topk_ids = torch.tensor(
            [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3], [0, 3], [1, 2], [2, 0], [3, 1], [0, 1], [2, 3]],
            dtype=torch.long,
        )
        self.topk_weight = torch.softmax(torch.randn(self.tokens, self.top_k), dim=-1)

    def test_matches_upstream_sort_path_full_experts(self):
        y_ref = _reference_moe_infer_sort(self.experts, self.x, self.topk_ids, self.topk_weight)
        y_new = moe_infer_local_experts(
            self.experts, self.x, self.topk_ids, self.topk_weight, 0, self.num_experts
        )
        assert torch.allclose(y_ref, y_new, rtol=1e-4, atol=1e-5)

    def test_ep_partial_sum_equals_full(self):
        y_full = moe_infer_local_experts(
            self.experts, self.x, self.topk_ids, self.topk_weight, 0, self.num_experts
        )
        y0 = moe_infer_local_experts(
            self.experts, self.x, self.topk_ids, self.topk_weight, 0, 2
        )
        y1 = moe_infer_local_experts(
            self.experts, self.x, self.topk_ids, self.topk_weight, 2, 4
        )
        assert torch.allclose(y_full, y0 + y1, rtol=1e-4, atol=1e-5)

    def test_none_slots_match_partial_range(self):
        # Rank0 view: only experts 0,1 materialized.
        experts_r0 = nn.ModuleList(
            [self.experts[0], self.experts[1], None, None]
        )
        y_slots = moe_infer_local_experts(
            experts_r0, self.x, self.topk_ids, self.topk_weight, 0, 2
        )
        y_range = moe_infer_local_experts(
            self.experts, self.x, self.topk_ids, self.topk_weight, 0, 2
        )
        assert torch.allclose(y_slots, y_range, rtol=1e-5, atol=1e-6)
        assert count_local_experts(SimpleNamespace(experts=experts_r0)) == 2


class TestDistHelperLocalOnlyWithNoneSlots:
    def test_experts_are_local_only_when_none_slotted(self):
        """Simulate 2-rank DistHelper module-name exchange with EP None slots."""

        class ToyMoE(nn.Module):
            def __init__(self, local_ids):
                super().__init__()
                self.gate = nn.Linear(4, 4, bias=False)
                self.shared = nn.Linear(4, 4, bias=False)
                self.experts = nn.ModuleList(
                    [nn.Linear(4, 4, bias=False) if i in local_ids else None for i in range(4)]
                )

        rank0 = ToyMoE({0, 1})
        rank1 = ToyMoE({2, 3})

        def names(m: nn.Module):
            return {n for n, mod in m.named_modules() if mod is not None}

        n0, n1 = names(rank0), names(rank1)
        shared = n0 & n1
        local0 = n0 - shared
        local1 = n1 - shared

        assert "gate" in shared
        assert "shared" in shared
        assert any(x.startswith("experts.0") or x == "experts.0" for x in local0) or "experts.0" in local0
        # named_modules for ModuleList children: "experts.0", "experts.1", ...
        assert "experts.0" in local0 and "experts.1" in local0
        assert "experts.2" in local1 and "experts.3" in local1
        assert "experts.0" not in shared
        assert "experts.2" not in shared


class TestEpInitPatchBuildsNoneSlots:
    def test_patched_init_respects_mocked_world(self):
        """Build a minimal stand-in modeling module and apply EP init patch."""
        from msmodelslim.model.kimi_k3 import ep_patches

        class FakeRMS(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

        class FakeGate(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(config.num_experts, config.hidden_size))

        class FakeMLP(nn.Module):
            def __init__(self, config, intermediate_size=None):
                super().__init__()
                self.down_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        class FakeExpert(nn.Module):
            def __init__(self, config, hidden_size=None, intermediate_size=None):
                super().__init__()
                self.w2 = nn.Linear(hidden_size or config.hidden_size, hidden_size or config.hidden_size, bias=False)

        class FakeMoe(nn.Module):
            pass

        modeling = SimpleNamespace(
            KimiSparseMoeBlock=FakeMoe,
            KimiBlockSparseMLP=FakeExpert,
            KimiMoEGate=FakeGate,
            KimiMLP=FakeMLP,
            KimiRMSNorm=FakeRMS,
        )

        assert ep_patches._patch_kimi_sparse_moe_block(modeling)

        cfg = SimpleNamespace(
            hidden_size=8,
            num_experts=8,
            num_experts_per_token=2,
            moe_renormalize=True,
            moe_intermediate_size=16,
            num_shared_experts=1,
            routed_expert_hidden_size=None,
            latent_moe_use_norm=False,
            rms_norm_eps=1e-5,
            hidden_act="silu",
        )

        with patch("msmodelslim.model.kimi_k3.ep_patches.dist") as mock_dist:
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 4
            mock_dist.get_rank.return_value = 1  # experts [2, 4)
            moe = modeling.KimiSparseMoeBlock(cfg)

        assert len(moe.experts) == 8
        assert count_local_experts(moe) == 2
        assert moe.experts_start_idx == 2 and moe.experts_end_idx == 4
        assert moe.experts[2] is not None and moe.experts[3] is not None
        assert moe.experts[0] is None and moe.experts[7] is None
        # Only local expert parameters appear in state_dict
        sd_keys = list(moe.state_dict().keys())
        assert any(k.startswith("experts.2.") for k in sd_keys)
        assert not any(k.startswith("experts.0.") for k in sd_keys)
        assert any(k.startswith("gate.") for k in sd_keys)
        assert any(k.startswith("shared_experts.") for k in sd_keys)
