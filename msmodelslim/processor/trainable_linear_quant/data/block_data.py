#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Block-level data contracts and default handler for TLQ."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, MutableSequence, Optional, Tuple

import torch

BlockInput = Tuple[MutableSequence[Any], Dict[str, Any]]
BlockOutput = Any


class TLQBlockDataHandler(ABC):
    """Block 数据格式处理器：提取/注入 hidden states，以及 loss mask。

    子类需实现四个与模型结构相关的方法；层间传播使用 ``propagate_outputs_to_inputs``。
    """

    @abstractmethod
    def extract_hidden_states(self, block_output: BlockOutput) -> torch.Tensor:
        """从 block forward 返回值中提取 hidden states（loss 与层间传播共用）。"""
        ...

    @abstractmethod
    def extract_input_hidden_states(self, block_input: BlockInput) -> torch.Tensor:
        """从 block 输入 ``(args, kwargs)`` 中提取主 hidden tensor。"""
        ...

    @abstractmethod
    def inject_hidden_states(self, block_input: BlockInput, hidden: torch.Tensor) -> None:
        """将 hidden states 就地写回 ``block_input``。"""
        ...

    @abstractmethod
    def get_loss_mask(
        self,
        block_input: BlockInput,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """返回 shape ``(B, S)`` 的 bool mask，True 表示参与 loss 计算。"""
        ...

    def propagate_outputs_to_inputs(
        self,
        datas: MutableSequence[BlockInput],
        propagation_outputs: List[BlockOutput],
    ) -> None:
        """用上一层输出替换当前 block 各 sample 的主输入 hidden states。"""
        for data, out in zip(datas, propagation_outputs):
            self.inject_hidden_states(data, self.extract_hidden_states(out))


class DefaultTLQBlockDataHandler(TLQBlockDataHandler):
    """默认 block 数据格式处理器。

    假设：
    - ``args[0]`` 是主输入 tensor，或 ``args[0][0]`` 为嵌套结构中的主 tensor
    - block forward 返回单个 Tensor，或 tuple/list 且第一个元素是 hidden states
    """

    def extract_input_hidden_states(self, block_input: BlockInput) -> torch.Tensor:
        return self._primary_input_tensor(block_input)

    def extract_hidden_states(self, block_output: Any) -> torch.Tensor:
        if isinstance(block_output, (tuple, list)):
            return block_output[0]
        if isinstance(block_output, torch.Tensor):
            return block_output
        raise TypeError(f"Unexpected block output type: {type(block_output)}")

    def inject_hidden_states(self, block_input: BlockInput, hidden: torch.Tensor) -> None:
        args, _kwargs = block_input
        first = args[0]
        if isinstance(first, torch.Tensor):
            args[0] = hidden
            return
        if isinstance(first, list) and len(first) > 0:
            first[0] = hidden
            return
        raise TypeError(
            f"Cannot inject hidden states into args[0] of type {type(first).__name__}"
        )

    @staticmethod
    def _primary_input_tensor(block_input: BlockInput) -> torch.Tensor:
        args, _kwargs = block_input
        first = args[0]
        if isinstance(first, torch.Tensor):
            return first
        if isinstance(first, (list, tuple)) and len(first) > 0:
            nested = first[0]
            if isinstance(nested, torch.Tensor):
                return nested
        raise TypeError(
            f"Cannot extract primary input tensor from args[0] of type {type(first).__name__}"
        )

    def get_loss_mask(
        self,
        block_input: BlockInput,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        kwargs = block_input[1]
        if "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
            mask = kwargs["attention_mask"]
            # Keep Boolean mask on the same device as reconstructed activations / loss.
            out = (mask.squeeze(1)[:, -1] == 0) if mask.dim() == 4 else mask.bool()
            return out.to(device=hidden_states.device)
        batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        return torch.ones((batch_size, seq_len), dtype=torch.bool, device=hidden_states.device)


def get_tlq_block_data_handler(adapter: Optional[object] = None) -> TLQBlockDataHandler:
    """从 adapter 解析 TLQ block 数据处理器，否则返回默认实现。"""
    if adapter is not None and hasattr(adapter, "get_tlq_block_data_handler"):
        data_handler = adapter.get_tlq_block_data_handler()
        if data_handler is not None:
            return data_handler
    return DefaultTLQBlockDataHandler()


__all__ = [
    "BlockInput",
    "BlockOutput",
    "DefaultTLQBlockDataHandler",
    "TLQBlockDataHandler",
    "get_tlq_block_data_handler",
]
