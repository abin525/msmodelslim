#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, MutableSequence, Optional, Tuple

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

    def capture_for_propagation(self, block_output: BlockOutput) -> torch.Tensor:
        """从 block 输出中提取应传给下一 block 的 hidden states。"""
        return self.extract_hidden_states(block_output)

    def inject_hidden_states(self, block_input: BlockInput, hidden: torch.Tensor) -> None:
        """将 hidden states 写回 ``block_input``（就地修改，兼容 runner 可变 datas）。"""
        ...

    def propagate_outputs_to_inputs(
        self,
        datas: MutableSequence[BlockInput],
        propagation_outputs: List[BlockOutput],
    ) -> None:
        """用上一层量化输出替换当前 block 各 sample 的主输入 hidden states。"""
        for data, out in zip(datas, propagation_outputs):
            hidden = self.capture_for_propagation(out)
            self.inject_hidden_states(data, hidden)

    def format_capture_outputs(self, outputs: List[BlockOutput]) -> List[BlockOutput]:
        """前向捕获后规范化输出列表（默认原样返回）。"""
        return list(outputs)

    def restore_request_outputs(self, pipeline_outputs: List[BlockOutput]) -> List[BlockOutput]:
        """将 pipeline 输出还原为 ``request.outputs`` 形态。"""
        return list(pipeline_outputs)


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
            block_input[0][0] = hidden  # type: ignore[index]
            return
        if isinstance(first, (list, tuple)) and len(first) > 0:
            block_input[0][0][0] = hidden  # type: ignore[index]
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
