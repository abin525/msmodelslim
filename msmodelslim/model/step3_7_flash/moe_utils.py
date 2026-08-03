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
Step-3.7-Flash MoE Model Utilities for Quantization

This module provides utilities to convert Step-3.7-Flash MoE models with
3D expert weights (MoELinear) into a format compatible with standard
quantization pipelines that expect nn.Linear layers.

Key Features:
    - Unstacks 3D expert weights (num_experts, out_features, in_features) into
      individual nn.Linear layers organized in a ModuleList
    - Memory-efficient weight transformation
    - Maintains functional equivalence with original MoE implementation
    - Enables standard W8A8 quantization without modifying core quantization logic
"""

__all__ = [
    'Step3p7MoeExpertMLP',
    'Step3p7MoEMLPWithUnpackExperts',
    'convert_step3p7_moe_to_unpacked',
]

import gc
from typing import Optional
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN

from msmodelslim.utils.logging import get_logger

logger = get_logger(__name__)


def sigmoid_routing_function(gating_output: torch.Tensor, topk: int,
                             renormalize: bool):
    """Sigmoid-based routing function (copied from Step-3.7-Flash modeling)."""
    gating_output = gating_output.float()
    gate_prob = torch.sigmoid(gating_output)
    gate_prob = gate_prob / gate_prob.sum(dim=-1, keepdim=True)
    topk_prob, indices = torch.topk(gate_prob, k=topk, dim=1)
    expert_topk_weight = topk_prob
    if renormalize:
        expert_topk_weight = expert_topk_weight / torch.sum(
            expert_topk_weight, dim=-1, keepdim=True)
    return expert_topk_weight, indices


class Step3p7MoeExpertMLP(nn.Module):
    """
    Single expert MLP with standard nn.Linear layers.

    This replaces a single expert's slice of the 3D MoELinear weights with
    explicit Linear layers, making it compatible with standard quantization logic.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: Optional[float] = None,
    ):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN["silu"]
        self.limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard MLP forward: down(act(gate) * up)"""
        up = self.up_proj(x)
        gate = self.act_fn(self.gate_proj(x))
        if self.limit is not None:
            gate = gate.clamp(min=None, max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.down_proj(gate * up)


class Step3p7MoEMLPWithUnpackExperts(nn.Module):
    """
    Sparse MoE block with unstacked expert weights.

    Replaces Step3p7MoEMLP by converting the fused 3D expert weights (MoELinear)
    into individual nn.Linear layers organized in a ModuleList.

    The routing logic is identical to the original Step3p7MoEMLP.
    """

    def __init__(
        self,
        config,
        original_moe_block=None,
        copy_weights: bool = False,
    ):
        super().__init__()

        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        self.hidden_size = config.hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size

        # Copy routing configuration from original
        if original_moe_block is not None:
            self.use_moe_router_bias = original_moe_block.use_moe_router_bias
            self.need_fp32_gate = original_moe_block.need_fp32_gate
            self.routed_scaling_factor = original_moe_block.routed_scaling_factor
            self.custom_routing_function = original_moe_block.custom_routing_function
            self.act_fn = original_moe_block.act_fn
            self.limit = original_moe_block.limit
        else:
            self.use_moe_router_bias = getattr(config, 'use_moe_router_bias', False)
            self.need_fp32_gate = getattr(config, 'need_fp32_gate', False)
            self.routed_scaling_factor = getattr(config, 'moe_router_scaling_factor', 1.0)
            self.custom_routing_function = None
            self.act_fn = ACT2FN["silu"]
            self.limit = None

        # Gate (router) - nn.Linear
        self.gate = nn.Linear(
            self.hidden_size, self.num_experts, bias=False
        )

        # Router bias (optional)
        if self.use_moe_router_bias:
            self.router_bias = nn.Parameter(
                torch.zeros(self.num_experts, dtype=torch.float32),
                requires_grad=False
            )
            self.custom_routing_function = self.router_bias_func
        elif original_moe_block is not None and hasattr(original_moe_block, 'router_bias'):
            self.router_bias = original_moe_block.router_bias
        elif getattr(config, 'moe_router_activation', 'softmax') == 'sigmoid':
            self.custom_routing_function = sigmoid_routing_function
        else:
            self.custom_routing_function = None

        # Experts are created lazily during _transform_weights_from_original
        # to avoid the overhead of creating 288 random-weighted Linear layers
        # only to immediately overwrite them.
        self.experts = nn.ModuleList()

        if copy_weights and original_moe_block is not None:
            self._transform_weights_from_original(original_moe_block)

    def router_bias_func(self, gating_output: torch.Tensor, topk: int,
                         renormalize: bool):
        """Routing function with bias (copied from Step-3.7-Flash modeling)."""
        gate_prob = torch.sigmoid(gating_output.float())
        gate_prob_with_bias = gate_prob + self.router_bias.unsqueeze(0)
        _, indices = torch.topk(gate_prob_with_bias, k=topk, dim=1)
        topk_prob = torch.gather(gate_prob, 1, indices)
        expert_topk_weight = topk_prob
        if renormalize:
            expert_topk_weight = expert_topk_weight / (
                torch.sum(expert_topk_weight, dim=-1, keepdim=True) + 1e-20)
        return expert_topk_weight, indices

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass with routing logic for unstacked experts."""
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, hidden_dim)

        # Router: compute routing weights for each token
        if self.need_fp32_gate:
            router_logits = torch.matmul(
                hidden_states_flat.to(torch.float32),
                self.gate.weight.t().to(torch.float32),
            )
        else:
            router_logits = self.gate(hidden_states_flat)

        if self.custom_routing_function:
            routing_weights, selected_experts = self.custom_routing_function(
                router_logits, self.top_k, renormalize=True)
        else:
            routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
            routing_weights, selected_experts = torch.topk(
                routing_weights, self.top_k, dim=-1)

        routing_weights = routing_weights * self.routed_scaling_factor

        # Initialize output tensor
        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=hidden_states_flat.dtype,
            device=hidden_states_flat.device)

        # One-hot encode selected experts to create expert mask
        expert_mask = F.one_hot(
            selected_experts, num_classes=self.num_experts
        ).permute(2, 1, 0)

        # Loop over all experts and compute outputs for assigned tokens
        for expert_idx in range(self.num_experts):
            idx, top_x = torch.where(expert_mask[expert_idx])
            if len(top_x) == 0:
                continue

            current_state = hidden_states_flat[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = (
                self.experts[expert_idx](current_state) *
                routing_weights[top_x, idx, None]
            )
            final_hidden_states.index_add_(
                0, top_x, current_hidden_states.to(hidden_states_flat.dtype))

        final_hidden_states = final_hidden_states.reshape(
            batch_size, sequence_length, hidden_dim)
        return final_hidden_states

    def _transform_weights_from_original(self, original_moe_block):
        """
        Transform 3D fused weights (MoELinear) into individual Linear layer weights.

        Creates experts lazily during weight transformation to avoid the overhead
        of pre-creating 288 random-weighted Linear layers.

        Original MoELinear weight shapes:
            - gate_proj.weight: (num_experts, intermediate_size, hidden_size)
            - up_proj.weight:   (num_experts, intermediate_size, hidden_size)
            - down_proj.weight: (num_experts, hidden_size, intermediate_size)

        Target Linear weight shapes:
            - gate_proj.weight: (intermediate_size, hidden_size)
            - up_proj.weight:   (intermediate_size, hidden_size)
            - down_proj.weight: (hidden_size, intermediate_size)
        """
        with torch.no_grad():
            # 1) Gate (router) weights
            gate_weight = original_moe_block.gate.weight.data
            self.gate.weight = nn.Parameter(
                gate_weight.contiguous(), requires_grad=False
            )

            # 2) Router bias
            if self.use_moe_router_bias and hasattr(original_moe_block, 'router_bias'):
                self.router_bias = nn.Parameter(
                    original_moe_block.router_bias.data.contiguous(),
                    requires_grad=False
                )

            # 3) Expert 3D weights: safely copy from CPU
            gate_proj_weight_3d = original_moe_block.gate_proj.weight.data.cpu()
            up_proj_weight_3d = original_moe_block.up_proj.weight.data.cpu()
            down_proj_weight_3d = original_moe_block.down_proj.weight.data.cpu()

            # Split 3D weights into per-expert 2D slices via unbind (faster than
            # repeated indexing in a Python loop), and create experts lazily.
            # Patch reset_parameters to no-op: the random init is immediately
            # overwritten with real weights, so skipping it saves ~40s per layer.
            with patch.object(nn.Linear, 'reset_parameters', lambda _self: None):
                gate_slices = gate_proj_weight_3d.unbind(0)
                up_slices = up_proj_weight_3d.unbind(0)
                down_slices = down_proj_weight_3d.unbind(0)

                for gate_w, up_w, down_w in zip(gate_slices, up_slices, down_slices):
                    expert = Step3p7MoeExpertMLP(
                        hidden_size=self.hidden_size,
                        intermediate_size=self.moe_intermediate_size,
                        swiglu_limit=self.limit,
                    )
                    expert.gate_proj.weight = nn.Parameter(gate_w, requires_grad=False)
                    expert.up_proj.weight = nn.Parameter(up_w, requires_grad=False)
                    expert.down_proj.weight = nn.Parameter(down_w, requires_grad=False)
                    self.experts.append(expert)

            # Free 3D weight tensors
            del gate_proj_weight_3d, up_proj_weight_3d, down_proj_weight_3d
            del gate_slices, up_slices, down_slices
            gc.collect()


def convert_step3p7_moe_to_unpacked(
    model,
    config,
    verbose: bool = True,
) -> None:
    """
    Convert all MoE layers in the model from Step3p7MoEMLP (with 3D MoELinear)
    to Step3p7MoEMLPWithUnpackExperts (with individual nn.Linear experts).

    This is called after full model loading to enable standard quantization.

    Args:
        model: Step3p7ForConditionalGeneration model instance
        config: Step3p7Config (top-level config, contains text_config)
        verbose: If True, log detailed progress information
    """
    text_config = config.text_config

    # Determine MoE layer indices from moe_layers_enum
    moe_layers_enum = getattr(text_config, 'moe_layers_enum', None)
    if moe_layers_enum is not None:
        if isinstance(moe_layers_enum, str):
            moe_layers_idx = [int(i) for i in moe_layers_enum.strip().split(',')]
        else:
            moe_layers_idx = [int(i) for i in moe_layers_enum]
    else:
        moe_layers_idx = list(range(1, text_config.num_hidden_layers))

    if verbose:
        logger.info(
            "Converting %s MoE layers to unstacked format (experts: %s, top_k: %s)...",
            len(moe_layers_idx), text_config.moe_num_experts, text_config.moe_top_k
        )

    language_model = model.model.language_model
    converted_count = 0

    for layer_idx in range(text_config.num_hidden_layers):
        if layer_idx not in moe_layers_idx:
            continue

        layer = language_model.layers[layer_idx]

        # Check if this layer has a MoE block
        if not hasattr(layer, 'moe'):
            continue

        original_moe_block = layer.moe

        # Verify it has MoELinear weights (gate_proj as 3D parameter)
        if not hasattr(original_moe_block, 'gate_proj'):
            if verbose:
                logger.warning(
                    "Layer %s does not have MoELinear weights, skipping.", layer_idx
                )
            continue

        if verbose:
            logger.info("Converting MoE layer at index %s...", layer_idx)

        # Create unstacked MoE block and transform weights
        unstacked_moe_block = Step3p7MoEMLPWithUnpackExperts(
            text_config,
            original_moe_block=original_moe_block,
            copy_weights=True,
        )
        unstacked_moe_block.eval()

        # Replace the MoE block in the layer
        layer.moe = unstacked_moe_block

        # Clean up original
        del original_moe_block
        gc.collect()

        converted_count += 1
        if verbose:
            logger.info("✓ MoE layer at index %s converted", layer_idx)

    if converted_count > 0:
        logger.info(
            "Successfully converted %s MoE layers to unstacked format.", converted_count
        )
    else:
        logger.info("No MoE layers found to convert.")