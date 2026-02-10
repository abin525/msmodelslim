#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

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
Qwen3-VL MoE Model Utilities for Quantization

This module provides utilities to convert Qwen3-VL MoE models with fused 3D expert weights
into a format compatible with standard quantization pipelines that expect nn.Linear layers.

Key Features:
    - Unstacks 3D expert weights (num_experts, hidden_size, expert_dim) into individual nn.Linear layers
    - Memory-efficient in-place weight transformation
    - Maintains functional equivalence with original MoE implementation
    - Enables standard W8A8 quantization without modifying core quantization logic
"""


import gc
from typing import Optional
import torch
import torch.nn as nn
from msmodelslim.utils.logging import get_logger
from transformers.activations import ACT2FN

logger = get_logger(__name__)


class Qwen3_5MoeExpertMLP(nn.Module):
    """Single expert MLP with separate gate_proj, up_proj, and down_proj layers."""
    
    def __init__(self, hidden_dim: int, intermediate_dim: int, act_fn):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.act_fn = act_fn
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the expert MLP.
        
        Args:
            x: Input tensor of shape (batch_size, hidden_dim)
        
        Returns:
            Output tensor of shape (batch_size, hidden_dim)
        """
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        down = self.down_proj(gate * up)
        return down


class Qwen3_5MoeExpertsWithMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        
        # Import ACT2FN here to avoid circular import

        
        self.act_fn = ACT2FN[config.hidden_act]
        
        # Create individual MLP experts
        self.experts = nn.ModuleList([
            Qwen3_5MoeExpertMLP(self.hidden_dim, self.intermediate_dim, self.act_fn)
            for _ in range(self.num_experts)
        ])
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass through the experts using MLP modules.
        
        This implementation maintains the same logic as the original Qwen3_5MoeExperts:
        1. Create expert mask to identify which tokens go to which experts
        2. For each active expert, process its assigned tokens
        3. Apply routing weights and accumulate results
        
        Args:
            hidden_states: Input tensor of shape (num_tokens, hidden_dim)
            top_k_index: Selected expert indices of shape (num_tokens, top_k)
            top_k_weights: Routing weights of shape (num_tokens, top_k)
        
        Returns:
            Output tensor of shape (num_tokens, hidden_dim)
        """
        final_hidden_states = torch.zeros_like(hidden_states)
        
        # Create expert mask to identify which tokens go to which experts
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)  # (num_experts, top_k, num_tokens)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        
        # Process each active expert
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            
            # Find which tokens are assigned to this expert
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            
            # Forward through the expert MLP
            current_hidden_states = self.experts[expert_idx](current_state)
            
            # Apply routing weights
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            
            # Accumulate results
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        
        return final_hidden_states


def convert_experts_to_mlp(
    original_experts,
    config,
) -> Qwen3_5MoeExpertsWithMLP:
    
    # Create new experts with MLP structure
    new_experts = Qwen3_5MoeExpertsWithMLP(config)
    
    # Transfer weights from original experts to new MLP experts
    with torch.no_grad():
        for expert_idx in range(config.num_experts):
            # Split gate_up_proj into gate and up components
            # Original shape: (num_experts, 2 * intermediate_dim, hidden_dim)
            gate_up_weight = original_experts.gate_up_proj[expert_idx]  # (2 * intermediate_dim, hidden_dim)
            
            # Split into gate and up
            gate_weight, up_weight = gate_up_weight.chunk(2, dim=0)
            
            # Transfer to new MLP expert
            new_experts.experts[expert_idx].gate_proj.weight.copy_(gate_weight)
            new_experts.experts[expert_idx].up_proj.weight.copy_(up_weight)
            new_experts.experts[expert_idx].down_proj.weight.copy_(
                original_experts.down_proj[expert_idx]
            )
            
    # Move to same device and dtype as original
    new_experts = new_experts.to(
        device=original_experts.gate_up_proj.device,
        dtype=original_experts.gate_up_proj.dtype
    )
    
    return new_experts

