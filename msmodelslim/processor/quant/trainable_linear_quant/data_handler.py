#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import torch

BlockInput = Tuple[Tuple[Any, ...], Dict[str, Any]]
BlockOutput = Any


class TLQBlockDataHandler(ABC):
    """Block 数据格式处理器，隔离模型差异。

    子类需实现 ``extract_hidden_states``，并可选择重写 ``batch_datas``。
    """

    @abstractmethod
    def extract_hidden_states(self, block_output: BlockOutput) -> torch.Tensor:
        """从 block forward 的返回值中提取 hidden states tensor。

        Args:
            block_output: block forward 的返回值

        Returns:
            hidden states tensor，用于 loss 计算和层间传播
        """
        ...

    def extract_input_hidden_states(self, block_input: BlockInput) -> torch.Tensor:
        """从 block 输入中提取主 tensor（通常是 hidden states）。

        Args:
            block_input: block 的输入 ``(args, kwargs)``

        Returns:
            主输入 tensor
        """
        ...

    def batch_inputs(
        self,
        samples: List[BlockInput],
    ) -> BlockInput:
        """将多个 sample 拼成一个 batch 的 ``BlockInput``。

        Args:
            samples: 待拼接的 sample 列表

        Returns:
            拼接后的 ``BlockInput``
        """
        args, kwargs = samples[0]
        return args, kwargs

    def get_loss_mask(
        self,
        block_input: BlockInput,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """获取 loss 计算的有效位置掩码。

        Args:
            block_input: block 的输入 ``(args, kwargs)``
            hidden_states: block 输出的 hidden states，shape ``(B, S, D)``

        Returns:
            bool mask，shape ``(B, S)``，True 表示该位置参与 loss 计算
        """
        ...


class DefaultTLQBlockDataHandler(TLQBlockDataHandler):
    """默认 block 数据格式处理器。

    假设：
    - ``args[0]`` 是主输入 tensor
    - block forward 返回单个 Tensor，或 tuple/list 且第一个元素是 hidden states
    """

    def extract_input_hidden_states(self, block_input: BlockInput) -> torch.Tensor:
        return block_input[0][0]

    def extract_hidden_states(self, block_output: Any) -> torch.Tensor:
        if isinstance(block_output, (tuple, list)):
            return block_output[0]
        if isinstance(block_output, torch.Tensor):
            return block_output
        raise TypeError(f"Unexpected block output type: {type(block_output)}")

    def get_loss_mask(
        self,
        block_input: BlockInput,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        kwargs = block_input[1]
        if "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
            mask = kwargs["attention_mask"]
            return (mask.squeeze(1)[:, -1] == 0) if mask.dim() == 4 else mask.bool()
        batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        return torch.ones((batch_size, seq_len), dtype=torch.bool, device=hidden_states.device)


def get_tlq_block_handler(adapter: Optional[object] = None) -> TLQBlockDataHandler:
    """获取 TLQ block handler。

    如果 adapter 提供了 ``get_tlq_block_handler`` 方法则优先使用，
    否则返回默认 handler。
    """
    if adapter is not None and hasattr(adapter, "get_tlq_block_handler"):
        handler = adapter.get_tlq_block_handler()
        if handler is not None:
            return handler
    return DefaultTLQBlockDataHandler()
