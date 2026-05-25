#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""TLQ Op 安装上下文与 block 内划分（source/target wrapper → Op 绑定单元）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence

import torch.nn as nn

from msmodelslim.core.graph.adapter_types import AdapterConfig
from msmodelslim.utils.exception import UnsupportedError

from .wrapper import TrainableLinearQuantWrapper


@dataclass
class TLQOpInstallSpec:
    """单条 TLQ Op 的安装上下文：子图类型 + 已 wrap 的 target/source 模块。"""

    subgraph_type: str
    target_modules: Dict[str, TrainableLinearQuantWrapper]
    source_module: Optional[nn.Module] = None


def smooth_group_id(cfg: AdapterConfig) -> str:
    targets = "+".join(sorted(cfg.mapping.targets))
    return f"{cfg.subgraph_type}:{cfg.mapping.source or 'none'}->{targets}"


def _linear_install_key(layer_path: str) -> str:
    return f"{layer_path}.linear"


def build_op_install_from_adapter(
    model: nn.Module,
    cfg: AdapterConfig,
    member_paths: List[str],
    wrappers_by_path: Dict[str, TrainableLinearQuantWrapper],
) -> TLQOpInstallSpec:
    """由 adapter 配置构建 Smooth 类 Op 安装单元；``target_modules`` 仅含 ``mapping.targets``。"""
    st = cfg.subgraph_type
    source = cfg.mapping.source
    if not source:
        raise UnsupportedError(f"adapter subgraph missing source: {cfg}")
    if st not in ("norm-linear", "linear-linear", "up-down", "ov"):
        raise UnsupportedError(f"unsupported adapter subgraph type: {st!r}")

    target_modules = {p: wrappers_by_path[p] for p in member_paths}
    source_module = model.get_submodule(source)

    if st in ("linear-linear", "up-down", "ov") and not member_paths:
        raise UnsupportedError(f"{st} missing targets: {cfg}")

    return TLQOpInstallSpec(
        subgraph_type=st,
        target_modules=target_modules,
        source_module=source_module,
    )


def _partition_linear_op_installs(
    wrappers_by_path: Dict[str, TrainableLinearQuantWrapper],
) -> Iterator[tuple[TLQOpInstallSpec, str]]:
    """逐 wrapped Linear 层生成 minmax/round 等单 Op 安装单元。"""
    for layer_path, wrapper in wrappers_by_path.items():
        spec = TLQOpInstallSpec(
            subgraph_type="linear",
            target_modules={layer_path: wrapper},
        )
        yield spec, _linear_install_key(layer_path)


def _partition_adapter_op_installs(
    subgraph_type: str,
    *,
    model: nn.Module,
    wrappers_by_path: Dict[str, TrainableLinearQuantWrapper],
    adapter_configs: Sequence[AdapterConfig],
) -> Iterator[tuple[TLQOpInstallSpec, str]]:
    """Smooth 类 Op：按 adapter ``get_adapter_config_for_subgraph`` 划分安装单元。"""
    for adapter_cfg in adapter_configs:
        if adapter_cfg.subgraph_type != subgraph_type:
            continue
        member_paths = [p for p in adapter_cfg.mapping.targets if p in wrappers_by_path]
        if not member_paths:
            continue
        try:
            spec = build_op_install_from_adapter(
                model, adapter_cfg, member_paths, wrappers_by_path
            )
        except UnsupportedError:
            continue
        yield spec, smooth_group_id(adapter_cfg)


def partition_op_installs(
    subgraph_types: Sequence[str],
    *,
    model: nn.Module,
    wrappers_by_path: Dict[str, TrainableLinearQuantWrapper],
    adapter_configs: Sequence[AdapterConfig],
) -> List[TLQOpInstallSpec]:
    """按 Op 启用的 subgraph 类型，划分当前 block 内全部 TLQ Op 安装单元。"""
    specs: List[TLQOpInstallSpec] = []
    seen: set[str] = set()
    for subgraph_type in subgraph_types:
        if subgraph_type == "linear":
            iterator = _partition_linear_op_installs(wrappers_by_path)
        else:
            iterator = _partition_adapter_op_installs(
                subgraph_type,
                model=model,
                wrappers_by_path=wrappers_by_path,
                adapter_configs=adapter_configs,
            )
        for spec, dedup_key in iterator:
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            specs.append(spec)
    return specs
