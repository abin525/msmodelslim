import torch
from torch import nn

from msmodelslim.utils.logging import get_logger


class FusedQKVLinear(nn.Module):
    """
    Fused QKV Linear layer that replaces separate q, k, v projections.
    Compatible with vLLM's QKVParallelLinear weight loading.
    """
    def __init__(self, q_proj: nn.Linear, k_proj: nn.Linear, v_proj: nn.Linear):
        super().__init__()
        # Verify dimensions match
        if not (q_proj.in_features == k_proj.in_features == v_proj.in_features):
            raise ValueError("Input features of q_proj, k_proj, and v_proj must match, got "
                             f"{q_proj.in_features}, {k_proj.in_features}, {v_proj.in_features}")
        if not (q_proj.out_features == k_proj.out_features == v_proj.out_features):
            raise ValueError("Output features of q_proj, k_proj, and v_proj must match, got "
                             f"{q_proj.out_features}, {k_proj.out_features}, {v_proj.out_features}")
        
        self.in_features = q_proj.in_features
        self.out_features = q_proj.out_features * 3  # q + k + v
        
        # Create fused weight: [3 * hidden_size, in_features]
        # Stack as [q_weight, k_weight, v_weight]
        fused_weight = torch.cat([
            q_proj.weight.data,
            k_proj.weight.data,
            v_proj.weight.data
        ], dim=0)
        
        self.weight = nn.Parameter(fused_weight)
        
        # Fuse bias if exists
        if q_proj.bias is not None:
            fused_bias = torch.cat([
                q_proj.bias.data,
                k_proj.bias.data,
                v_proj.bias.data
            ], dim=0)
            self.bias = nn.Parameter(fused_bias)
        else:
            self.register_parameter('bias', None)
    
    def forward(self, x):
        return nn.functional.linear(x, self.weight, self.bias)


def patch_visual_attention_forward(attn_module: nn.Module) -> None:
    """
    Patch the visual attention forward method to use fused qkv.
    Maintains compatibility with original Qwen2_5OmniVisionAttention forward logic.

    Args:
        attn_module: The attention module with fused qkv
    """
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        apply_rotary_pos_emb_vision,
        eager_attention_forward,
    )

    def patched_forward(
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]

        # Use fused qkv projection: [seq_length, 3 * dim]
        qkv = attn_module.qkv(hidden_states)

        # Split into q, k, v: each [seq_length, dim]
        qkv = qkv.reshape(seq_length, 3, attn_module.dim)
        query_states, key_states, value_states = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # Reshape for attention: [seq_length, num_heads, head_dim]
        query_states = query_states.reshape(seq_length, attn_module.num_heads, -1)
        key_states = key_states.reshape(seq_length, attn_module.num_heads, -1)
        value_states = value_states.reshape(seq_length, attn_module.num_heads, -1)

        # Apply rotary position embeddings
        query_states = apply_rotary_pos_emb_vision(query_states.unsqueeze(0), rotary_pos_emb).squeeze(0)
        key_states = apply_rotary_pos_emb_vision(key_states.unsqueeze(0), rotary_pos_emb).squeeze(0)

        # Transpose for attention: [num_heads, seq_length, head_dim]
        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        # Select attention implementation
        attention_interface = eager_attention_forward

        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        splits = [
            torch.split(
                tensor,
                lengths.tolist(),
                dim=2
            )
            for tensor in (
                query_states,
                key_states,
                value_states
            )
        ]

        attn_outputs = [
            attention_interface(
                attn_module,
                q,
                k,
                v,
                attention_mask=None,
                scaling=attn_module.scaling,
                dropout=0.0 if not attn_module.training else attn_module.attention_dropout,
                is_causal=False,
                **kwargs,
            )[0]
            for q, k, v in zip(*splits)
        ]
        attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = attn_module.proj(attn_output)

        return attn_output

    # Replace forward method
    attn_module.forward = patched_forward


def fuse_visual_qkv(model: nn.Module) -> None:
    """
    Fuse visual attention q, k, v projections into a single qkv projection.
    This matches vLLM's QKVParallelLinear structure for weight loading compatibility.

    Args:
        model: The Qwen2.5-Omni thinker model
    """
    vision_config = model.config.thinker_config.vision_config
    num_blocks = vision_config.depth

    get_logger().info("Fusing visual attention QKV projections for vLLM compatibility...")

    for block_idx in range(num_blocks):
        try:
            # Get the attention module
            attn_module = model.visual.blocks[block_idx].attn

            # Get q, k, v projections
            q_proj = attn_module.q
            k_proj = attn_module.k
            v_proj = attn_module.v

            # Create fused QKV layer
            fused_qkv = FusedQKVLinear(q_proj, k_proj, v_proj)

            # Replace q, k, v with fused qkv
            attn_module.qkv = fused_qkv

            # Remove original q, k, v to save memory
            delattr(attn_module, 'q')
            delattr(attn_module, 'k')
            delattr(attn_module, 'v')

            # Modify forward to use qkv instead of q, k, v
            patch_visual_attention_forward(attn_module)

            get_logger().debug(f"Fused visual block {block_idx} attention QKV")

        except Exception as e:
            get_logger().warning(f"Failed to fuse visual block {block_idx} attention QKV: {e}")
            raise

    get_logger().info(f"Successfully fused {num_blocks} visual attention QKV layers")
