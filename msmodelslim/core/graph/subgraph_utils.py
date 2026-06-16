#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Subgraph 类型名与 Smooth/TLQ 公用辅助函数。"""

from __future__ import annotations

from typing import Any, Iterator, List, Optional, Sequence, Tuple, Type

import torch.nn as nn

from msmodelslim.utils.exception import UnsupportedError

from .subgraph_type import (
    LinearLinearSubgraph,
    LinearSubgraph,
    NormLinearSubgraph,
    NonFusionSubgraph,
    OVSubgraph,
    Subgraph,
    UpDownSubgraph,
)

_SUBGRAPH_CLASS_TO_TYPE_NAME: dict[Type[Subgraph], str] = {
    LinearSubgraph: "linear",
    NonFusionSubgraph: "non-fusion",
    NormLinearSubgraph: "norm-linear",
    LinearLinearSubgraph: "linear-linear",
    OVSubgraph: "ov",
    UpDownSubgraph: "up-down",
}


def subgraph_type_name(subgraph: Subgraph) -> str:
    """返回子图类型字符串（与 ``AdapterConfig.subgraph_type`` / TLQ Op 一致）。"""
    for cls, name in _SUBGRAPH_CLASS_TO_TYPE_NAME.items():
        if isinstance(subgraph, cls):
            return name
    raise UnsupportedError(f"unknown subgraph type: {type(subgraph).__name__}")


def non_fusion_smooth_linear_names(
    adapter_subgraph_type: str, target_names: Sequence[str]
) -> List[str]:
    """非融合子图传给 smooth 算法的 linear 名称。"""
    if adapter_subgraph_type == "norm-linear":
        return list(target_names)
    if target_names:
        return [target_names[0]]
    return []


def smooth_source_module(subgraph: Subgraph) -> Optional[nn.Module]:
    """Smooth act 融合用的 source 模块（norm / 上游 linear / v_proj / up_proj）。"""
    if isinstance(subgraph, NormLinearSubgraph):
        return subgraph.norm
    if isinstance(subgraph, LinearLinearSubgraph):
        return subgraph.linear1
    if isinstance(subgraph, OVSubgraph):
        return subgraph.v_proj
    if isinstance(subgraph, UpDownSubgraph):
        return subgraph.up_proj
    if isinstance(subgraph, (LinearSubgraph, NonFusionSubgraph)):
        return None
    raise UnsupportedError(f"smooth_source_module unsupported for {type(subgraph).__name__}")


def resolve_attention_heads(
    model: nn.Module,
    adapter: Optional[Any] = None,
) -> tuple[int, int]:
    """从 adapter 或 ``model.config`` 解析 attention / KV head 数。"""
    get_attn = getattr(adapter, "get_num_attention_heads", None) if adapter else None
    get_kv = getattr(adapter, "get_num_key_value_heads", None) if adapter else None
    if callable(get_attn) and callable(get_kv):
        return int(get_attn()), int(get_kv())

    cfg = getattr(model, "config", None)
    if cfg is None:
        raise UnsupportedError(
            "model must expose config or adapter must implement "
            "get_num_attention_heads/get_num_key_value_heads"
        )
    n_attn = None
    for key in ("num_attention_heads", "n_head", "num_heads", "heads_num"):
        n_attn = getattr(cfg, key, None)
        if n_attn is not None:
            break
    if not n_attn:
        raise UnsupportedError(
            "model.config must have num_attention_heads, n_head or num_heads"
        )
    n_kv = getattr(cfg, "num_key_value_heads", None) or n_attn
    return int(n_attn), int(n_kv)


def iter_subgraph_target_modules(
    subgraph: Subgraph,
) -> Iterator[Tuple[str, nn.Module]]:
    """遍历子图中作为量化/训练目标的 ``(layer_path, module)``。"""
    if isinstance(subgraph, LinearSubgraph):
        yield subgraph.linear_name or "", subgraph.linear
        return
    if isinstance(subgraph, NonFusionSubgraph):
        names = subgraph.linear_names or []
        for idx, linear in enumerate(subgraph.linears):
            yield (names[idx] if idx < len(names) else ""), linear
        return
    if isinstance(subgraph, NormLinearSubgraph):
        names = subgraph.linear_names or []
        for idx, linear in enumerate(subgraph.linears):
            yield (names[idx] if idx < len(names) else ""), linear
        return
    if isinstance(subgraph, LinearLinearSubgraph):
        yield subgraph.linear2_name or "", subgraph.linear2
        return
    if isinstance(subgraph, OVSubgraph):
        yield subgraph.o_proj_name or "", subgraph.o_proj
        return
    if isinstance(subgraph, UpDownSubgraph):
        yield subgraph.down_proj_name or "", subgraph.down_proj
        return
    raise UnsupportedError(f"unsupported subgraph type: {type(subgraph).__name__}")


def subgraph_target_linear_names(subgraph: Subgraph) -> List[str]:
    """子图内作为量化/训练目标的 Linear 模块名。"""
    return [name for name, _ in iter_subgraph_target_modules(subgraph) if name]
