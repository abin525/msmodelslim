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

The GLM-4.6V safetensors checkpoint stores expert weights as separate 2D tensors:
    mlp.experts.{i}.gate_proj.weight  shape (intermediate, hidden)
    mlp.experts.{i}.up_proj.weight    shape (intermediate, hidden)
    mlp.experts.{i}.down_proj.weight  shape (hidden, intermediate)

However the HF model definition (Glm4vMoeTextNaiveMoe) stores all experts in two
fused 3D Parameters:
    gate_up_proj  shape (E, 2*intermediate, hidden)
    down_proj     shape (E, hidden, intermediate)

These utilities convert Glm4vMoeTextMoE to an Unstacked layout so that
_get_state_dict can load safetensors weights directly into named nn.Linear modules.
"""

from __future__ import annotations

import gc

import torch
import torch.nn as nn
from transformers.activations import ACT2FN
from transformers.models.glm4v_moe.modeling_glm4v_moe import (
    Glm4vMoeTextMoE,
    Glm4vMoeTextNaiveMoe,
)

__all__ = [
    "UnstackedGlm4vTextExpertMLP",
    "UnstackedGlm4vNaiveMoe",
    "UnstackedGlm4vMoeTextMoE",
]


class UnstackedGlm4vTextExpertMLP(nn.Module):
    """Single expert MLP using nn.Linear, matching the safetensors key layout."""

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str, dtype=None):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class UnstackedGlm4vNaiveMoe(nn.Module):
    """
    Replacement for Glm4vMoeTextNaiveMoe using per-expert nn.Linear layers.

    The token-dispatch forward logic is identical to Glm4vMoeTextNaiveMoe.forward
    (modeling_glm4v_moe.py L242-266); the only difference is that each expert is
    called via self.experts[i](x) instead of F.linear with 3D Parameter slices.
    """

    def __init__(self, config, original_naive_moe: Glm4vMoeTextNaiveMoe):
        super().__init__()
        self.num_experts = config.num_local_experts
        dtype = next(original_naive_moe.parameters()).dtype
        self.experts = nn.ModuleList([
            UnstackedGlm4vTextExpertMLP(
                config.hidden_size,
                config.moe_intermediate_size,
                config.hidden_act,
                dtype=dtype,
            )
            for _ in range(self.num_experts)
        ])

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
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
            current_hidden_states = self.experts[expert_idx](hidden_states[token_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        
        return final_hidden_states


class UnstackedGlm4vMoeTextMoE(Glm4vMoeTextMoE):
    """
    Drop-in replacement for Glm4vMoeTextMoE that uses UnstackedGlm4vNaiveMoe as experts.

    Subclasses Glm4vMoeTextMoE so that route_tokens_to_experts and forward are
    inherited unchanged (modeling_glm4v_moe.py L289-322). Only __init__ is overridden:
      - Bypasses Glm4vMoeTextMoE.__init__ to avoid allocating fresh 3D Parameters.
      - Transplants gate and shared_experts from original_moe (no weight copy).
      - Replaces original_moe.experts with UnstackedGlm4vNaiveMoe.
      - Frees the freshly-allocated (empty) 3D Parameter tensors immediately.
    """

    def __init__(self, config, original_moe: Glm4vMoeTextMoE):
        # Call nn.Module.__init__ directly to skip Glm4vMoeTextMoE.__init__,
        # which would allocate new 3D Parameter tensors we don't need.
        nn.Module.__init__(self)

        # Scalar config attributes required by the inherited route_tokens_to_experts / forward
        self.config = original_moe.config
        self.n_routed_experts = original_moe.n_routed_experts
        self.n_group = original_moe.n_group
        self.topk_group = original_moe.topk_group
        self.norm_topk_prob = original_moe.norm_topk_prob
        self.routed_scaling_factor = original_moe.routed_scaling_factor
        self.top_k = original_moe.top_k

        # Reuse gate (TopkRouter) and shared_experts from original_moe without copying
        self.gate = original_moe.gate
        self.shared_experts = original_moe.shared_experts

        # Replace fused 3D experts with per-expert nn.Linear modules
        self.experts = UnstackedGlm4vNaiveMoe(config, original_moe.experts)

        # Free the empty 3D Parameter tensors that were allocated by Glm4vMoeTextNaiveMoe.__init__
        for attr in ("gate_up_proj", "down_proj"):
            if hasattr(original_moe.experts, attr):
                delattr(original_moe.experts, attr)
        gc.collect()
