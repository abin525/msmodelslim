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
import torch
import torch.nn as nn

from msmodelslim.utils.logging import get_logger


def remove_zero_and_shift(matrix):
    """
    对输入矩阵逐行删除第一个零元素，其余元素左移，末尾补零。

    用于 MTP 预处理：将 input_ids 序列中 padding 的零移除，序列整体向左移动一位，
    使得每个 token 的预测目标变为"下一个 token"。

    Args:
        matrix: 输入张量，形状 (batch_size, seq_len)

    Returns:
        处理后的张量，形状与输入相同，每行第一个零被移除，末尾补零
    """
    n, m = matrix.shape

    zero_pos = (matrix == 0).int().argmax(dim=1)

    col_indices = torch.arange(m, device=matrix.device).expand(n, -1)
    mask = (col_indices != zero_pos.unsqueeze(1))

    filtered = matrix[mask].view(n, m - 1)

    result = torch.cat([filtered, torch.zeros(n, 1, device=matrix.device)], dim=1)

    return result.to(matrix)


class GLM4MoeRMSNorm(nn.Module):
    """
    GLM4-MoE 专用的 RMS 归一化层。

    与 T5LayerNorm 等价的 RMSNorm 实现，对输入沿最后一维计算均方根并归一化。
    用于 MTP 模块中的 enorm（embedding 归一化）和 hnorm（hidden states 归一化）。
    """
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class SharedHead(nn.Module):
    """
    MTP 的共享输出头（Shared Head）。

    由 RMSNorm + Linear 组成，将 MTP Decoder Layer 的输出映射到词表维度，
    用于预测后续 token。其 head.weight 复用 backbone 的 lm_head.weight。

    结构: hidden_states → RMSNorm → Linear(hidden_size, vocab_size) → logits
    """
    def __init__(self, config):
        super().__init__()
        self.norm = GLM4MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, hidden_states):
        """
        前向传播：先归一化再映射到词表。

        Args:
            hidden_states: MTP Decoder Layer 的输出，形状 (batch, seq_len, hidden_size)

        Returns:
            logits: 预测 logits，形状 (batch, seq_len, vocab_size)
        """
        normalized_states = self.norm(hidden_states)
        logits = self.head(normalized_states)
        return logits


class MTPLayer(nn.Module):
    """
    Multi-Token Prediction（多 token 预测）层的完整组件。

    该模块封装了 MTP 所需的所有子模块：
    - enorm: 对 shifted input_ids 的 embedding 做 RMSNorm
    - hnorm: 对 backbone 倒数第二层 hidden states 做 RMSNorm
    - eh_proj: 将拼接后的 [embedding, hidden_states] 投影回 hidden_size
    - shared_head: 最终输出头，预测下一个 token
    - embed_tokens: 嵌入层，与 backbone 的 model.embed_tokens 共享权重

    该模块本身不执行 forward，它的子模块会被 wrap_mtp_decoder() 注入到
    目标 Decoder Layer 上，由 mtp_preprocess() 编排调用顺序。
    """
    def __init__(self, config):
        super().__init__()
        self.enorm = GLM4MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.hnorm = GLM4MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.shared_head = SharedHead(config)

        self.eh_proj = nn.Linear(
            config.hidden_size * 2,
            config.hidden_size,
            bias=False
        )
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size
        )


def wrap_mtp_decoder(mtp_decoder: nn.Module, mtp_layer: nn.Module):
    """
    将 MTPLayer 的所有子模块注入到目标 Decoder Layer 上。

    通过 setattr 将 MTPLayer 的 enorm、hnorm、shared_head、eh_proj、embed_tokens
    五个子模块挂载到指定的 DecoderLayer 实例上，使其具备 MTP 前向传播能力。

    此函数在 load_mtp_if_not_load() 中被调用，确保 MTP 模块只加载一次。

    Args:
        mtp_decoder: 待注入 MTP 子模块的目标 Decoder Layer（通常为最后一层）
        mtp_layer: 已加载权重的 MTPLayer 实例
    """
    get_logger().debug('Start to wrap mtp')
    mtp_decoder.enorm = mtp_layer.enorm
    mtp_decoder.hnorm = mtp_layer.hnorm
    mtp_decoder.shared_head = mtp_layer.shared_head
    mtp_decoder.eh_proj = mtp_layer.eh_proj
    mtp_decoder.embed_tokens = mtp_layer.embed_tokens
    get_logger().debug('Success to wrap mtp')