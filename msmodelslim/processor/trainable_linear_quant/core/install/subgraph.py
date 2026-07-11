#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""TLQ Op 作用域子图：wrap 后划分安装子图；从 ``Subgraph`` 解析 ``TrainableLinearQuantWrapper``。"""

from __future__ import annotations

from typing import AbstractSet, Dict, Iterator, List, Optional, Sequence, Type, TYPE_CHECKING

import torch.nn as nn

from msmodelslim.core.graph.adapter_types import AdapterConfig
from msmodelslim.core.graph.subgraph_builder import build_subgraph_from_adapter
from msmodelslim.core.graph.subgraph_type import LinearSubgraph, Subgraph
from msmodelslim.core.graph.subgraph_utils import iter_subgraph_target_modules
from msmodelslim.utils.exception import UnsupportedError

from msmodelslim.processor.trainable_linear_quant.core.quant.wrapper import TrainableLinearQuantWrapper

if TYPE_CHECKING:
    from .ops.base import TLQOp, TLQOpConfig


def subgraph_types_for_op_install(
    op_cls: Type["TLQOp"],
    config: "TLQOpConfig",
) -> Sequence[str]:
    """按 Op 配置决定安装时划分的 subgraph 类型（配置驱动，无 config 字段时用类声明全集）。"""
    enabled = getattr(config, "enable_subgraph_type", None)
    if enabled is not None:
        return tuple(enabled)
    return op_cls.SUPPORTED_SUBGRAPH_TYPES


def wrappers_from_subgraph(subgraph: Subgraph) -> Dict[str, TrainableLinearQuantWrapper]:
    """从子图 target 字段收集 ``layer_path -> wrapper``（须已在 block 内 wrap）。"""
    result: Dict[str, TrainableLinearQuantWrapper] = {}
    for layer_path, module in iter_subgraph_target_modules(subgraph):
        if not isinstance(module, TrainableLinearQuantWrapper):
            path = layer_path or getattr(module, "layer_path", "")
            raise UnsupportedError(
                f"TLQ target {path!r} must be TrainableLinearQuantWrapper after block wrap, "
                f"got {type(module).__name__}"
            )
        path = layer_path or module.layer_path
        if not path:
            raise UnsupportedError(
                f"cannot resolve layer path for wrapper in {type(subgraph).__name__}"
            )
        result[path] = module
    if not result:
        raise UnsupportedError(f"no TLQ targets in subgraph {type(subgraph).__name__}")
    return result


def smooth_group_id(cfg: AdapterConfig) -> str:
    targets = "+".join(sorted(cfg.mapping.targets))
    return f"{cfg.subgraph_type}:{cfg.mapping.source or 'none'}->{targets}"


def _linear_install_key(layer_path: str) -> str:
    return f"{layer_path}.linear"


def build_subgraph_from_adapter_for_tlq(
    model: nn.Module,
    cfg: AdapterConfig,
    wrapped_paths: AbstractSet[str],
    *,
    adapter: Optional[object] = None,
) -> Subgraph:
    """wrap 后由 adapter 建子图；校验 target 均在 ``wrapped_paths`` 且为 wrapper。"""
    if not cfg.mapping.targets or not any(t in wrapped_paths for t in cfg.mapping.targets):
        raise UnsupportedError(f"adapter targets not wrapped in block: {cfg}")
    built = build_subgraph_from_adapter(model, cfg, adapter=adapter)
    if built is None:
        raise UnsupportedError(f"failed to build subgraph from adapter: {cfg}")
    wrappers = wrappers_from_subgraph(built.subgraph)
    if not wrappers.keys() <= set(wrapped_paths):
        extra = set(wrappers) - set(wrapped_paths)
        raise UnsupportedError(f"subgraph targets not in wrapped_paths: {extra}")
    return built.subgraph


def _partition_linear_subgraphs(
    wrappers_by_path: Dict[str, TrainableLinearQuantWrapper],
) -> Iterator[tuple[Subgraph, str]]:
    for layer_path in sorted(wrappers_by_path):
        wrapper = wrappers_by_path[layer_path]
        yield LinearSubgraph(linear=wrapper, linear_name=layer_path), _linear_install_key(
            layer_path
        )


def _partition_adapter_subgraphs(
    subgraph_type: str,
    *,
    model: nn.Module,
    wrapped_paths: AbstractSet[str],
    adapter_configs: Sequence[AdapterConfig],
    adapter: Optional[object] = None,
) -> Iterator[tuple[Subgraph, str]]:
    for adapter_cfg in adapter_configs:
        if adapter_cfg.subgraph_type != subgraph_type:
            continue
        if not any(p in wrapped_paths for p in adapter_cfg.mapping.targets):
            continue
        try:
            subgraph = build_subgraph_from_adapter_for_tlq(
                model, adapter_cfg, wrapped_paths, adapter=adapter
            )
        except UnsupportedError:
            continue
        yield subgraph, smooth_group_id(adapter_cfg)


def partition_op_subgraphs(
    subgraph_types: Sequence[str],
    model: nn.Module,
    wrappers_by_path: Dict[str, TrainableLinearQuantWrapper],
    adapter_configs: Sequence[AdapterConfig],
    adapter: Optional[object] = None,
) -> List[Subgraph]:
    """按 Op 启用的 subgraph 类型划分安装子图（须先 wrap block linears）。"""
    wrapped_paths = set(wrappers_by_path)
    subgraphs: List[Subgraph] = []
    seen: set[str] = set()
    for subgraph_type in subgraph_types:
        if subgraph_type == "linear":
            iterator = _partition_linear_subgraphs(wrappers_by_path)
        else:
            iterator = _partition_adapter_subgraphs(
                subgraph_type,
                model=model,
                wrapped_paths=wrapped_paths,
                adapter_configs=adapter_configs,
                adapter=adapter,
            )
        for subgraph, dedup_key in iterator:
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            subgraphs.append(subgraph)
    return subgraphs
