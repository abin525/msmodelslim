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
"""
GLM-4.6V MoE Model Utilities for Quantization

Converts Glm4vMoeTextMoE (Glm4vMoeTextNaiveMoe with 3D fused weights) to a quantization-friendly
layout where each expert uses individual nn.Linear layers.
"""

__all__ = [
    'UnstackedGlm4vTextExpertMLP',
    'UnstackedGlm4vNaiveMoe',
    'UnstackedGlm4vMoeTextMoE',
]

import gc
import torch
import torch.nn as nn
from transformers.activations import ACT2FN
from transformers.models.glm4v_moe.modeling_glm4v_moe import (
    Glm4vMoeTextMoE,
    Glm4vMoeTextNaiveMoe,
    Glm4vMoeTextTopkRouter,
    Glm4vMoeTextMLP,
)
from transformers.models.glm4v_moe.configuration_glm4v_moe import Glm4vMoeTextConfig
from msmodelslim.utils.logging import get_logger
from msmodelslim.pytorch.llm_ptq.accelerate_adapter.hook_adapter import PrepareWeight


class UnstackedGlm4vTextExpertMLP(nn.Module):
    """Single expert MLP with explicit nn.Linear layers.

    Replaces one expert's slice of the 3D fused NaiveMoe weights.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        dtype=None,
    ):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class UnstackedGlm4vNaiveMoe(nn.Module):
    """Unstacked replacement for Glm4vMoeTextNaiveMoe.

    Provides the same (hidden_states, top_k_index, top_k_weights) forward
    interface but using individual nn.Linear layers per expert.

    Original weight shapes (for reference):
        gate_up_proj: (num_experts, 2 * intermediate_dim, hidden_dim)
        down_proj:    (num_experts, hidden_dim, intermediate_dim)
    """

    def __init__(
        self,
        config: "Glm4vMoeTextConfig",
        original_naive_moe: "Glm4vMoeTextNaiveMoe",
    ):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size

        dtype = next(original_naive_moe.parameters()).dtype
        self.experts = nn.ModuleList([
            UnstackedGlm4vTextExpertMLP(
                self.hidden_dim,
                self.intermediate_dim,
                config.hidden_act,
                dtype=dtype,
            )
            for _ in range(self.num_experts)
        ])
        self._transform_weights(original_naive_moe)

    def _transform_weights(self, original: "Glm4vMoeTextNaiveMoe"):
        """Unstack 3D fused weights into per-expert nn.Linear weights (in-place free).

        gate_up_proj[i]   -> (2*D, H)
          gate_proj.weight = gate_up_proj[i][:D, :]    shape (D, H)  [Linear weight]
          up_proj.weight   = gate_up_proj[i][D:, :]    shape (D, H)
        down_proj[i]      -> (H, D)
          down_proj.weight = down_proj[i]              shape (H, D)
        """
        with torch.no_grad():
            with PrepareWeight(original):
                full_gate_up = original.gate_up_proj.data.cpu()  # (E, 2D, H)
                full_down = original.down_proj.data.cpu()        # (E, H, D)

            D = self.intermediate_dim
            for i in range(self.num_experts):
                gate_weight = full_gate_up[i, :D, :]   # (D, H)
                up_weight = full_gate_up[i, D:, :]     # (D, H)
                down_weight = full_down[i]              # (H, D)

                self.experts[i].gate_proj.weight = nn.Parameter(
                    gate_weight.contiguous(), requires_grad=False
                )
                self.experts[i].up_proj.weight = nn.Parameter(
                    up_weight.contiguous(), requires_grad=False
                )
                self.experts[i].down_proj.weight = nn.Parameter(
                    down_weight.contiguous(), requires_grad=False
                )

            del full_gate_up, full_down

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Mirrors Glm4vMoeTextNaiveMoe.forward but with individual Linear layers."""
        final_hidden_states = torch.zeros_like(hidden_states)

        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_tensor in expert_hit:
            expert_idx = expert_idx_tensor[0].item()
            if expert_idx >= self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            current_hidden_states = self.experts[expert_idx](current_state)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states


class UnstackedGlm4vMoeTextMoE(nn.Module):
    """Quantization-friendly replacement for Glm4vMoeTextMoE.

    Preserves the full routing logic and shared_experts; only the fused
    NaiveMoe experts(Glm4vMoeTextNaiveMoe) are replaced by individual nn.Linear-based MLPs.

    This is a drop-in replacement for Glm4vMoeTextMoE in the decoder layer,
    maintaining the same forward(hidden_states) -> Tensor interface.
    """

    def __init__(
        self,
        config: "Glm4vMoeTextConfig",
        original_moe: "Glm4vMoeTextMoE",
    ):
        super().__init__()

        self.config = config
        self.n_routed_experts = config.n_routed_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.top_k = config.num_experts_per_tok

        # Keep gate (TopkRouter) and shared_experts as-is
        self.gate = original_moe.gate
        self.shared_experts = original_moe.shared_experts

        # Replace fused 3D experts with unstacked per-expert Linear layers
        self.experts = UnstackedGlm4vNaiveMoe(config, original_moe.experts)

        # Free the original 3D fused weights immediately
        _free_naive_moe_weights(original_moe.experts)

    def route_tokens_to_experts(self, router_logits):
        """Mirrors Glm4vMoeTextMoE.route_tokens_to_experts."""
        router_logits = router_logits.sigmoid()
        router_logits_for_choice = router_logits + self.gate.e_score_correction_bias
        group_scores = (
            router_logits_for_choice
            .view(-1, self.n_group, self.n_routed_experts // self.n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, self.n_routed_experts // self.n_group)
            .reshape(-1, self.n_routed_experts)
        )
        scores_for_choice = router_logits_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = router_logits.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = topk_weights / denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Mirrors Glm4vMoeTextMoE.forward."""
        residuals = hidden_states
        orig_shape = hidden_states.shape
        router_logits = self.gate(hidden_states)
        topk_indices, topk_weights = self.route_tokens_to_experts(router_logits)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states


def _free_naive_moe_weights(naive_moe: "Glm4vMoeTextNaiveMoe"):
    """Release 3D fused weight tensors from original NaiveMoe to save memory."""
    for attr in ("gate_up_proj", "down_proj"):
        if hasattr(naive_moe, attr):
            delattr(naive_moe, attr)
    gc.collect()
