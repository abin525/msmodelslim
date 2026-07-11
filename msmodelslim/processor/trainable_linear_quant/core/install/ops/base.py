#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""可训练 TLQ Op 基类、配置与工厂。"""

import copy
from abc import ABC, abstractmethod
from typing import ClassVar, Dict, List, Optional, Sequence, Type

import torch
from pydantic import Field
from torch import nn

from msmodelslim.core.graph.subgraph_type import Subgraph
from msmodelslim.core.graph.subgraph_utils import subgraph_type_name
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.plugin import TypedConfig, TypedFactory
from msmodelslim.utils.plugin.plugin_utils import list_registered_plugin_types, load_plugin_component_class

from msmodelslim.processor.trainable_linear_quant.core.install.subgraph import wrappers_from_subgraph
from msmodelslim.processor.trainable_linear_quant.core.quant.wrapper import TrainableLinearQuantWrapper

TRAIN_OPERATION_ENTRY_GROUP = "msmodelslim.train_operation.plugins"


@TypedConfig.plugin_entry(entry_point_group=TRAIN_OPERATION_ENTRY_GROUP)
class TLQOpConfig(TypedConfig):
    """可训练 TLQ Op 插件配置。"""

    type: TypedConfig.TypeField
    lr: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="该 Op 可训练参数学习率；未指定时使用 train_config.lr",
    )


class TLQOp(ABC):
    """可训练 TLQ Op 基类。

    Per-linear ops（minmax_tune / round_tune）通过 ``layer_path`` + ``wrapper`` 安装；
    subgraph ops（trainable_smooth）通过 ``Subgraph`` + adapter 拓扑安装。
    """

    SUPPORTED_SUBGRAPH_TYPES: ClassVar[Sequence[str]] = ()

    op_id: str
    config: TLQOpConfig
    target_modules: Dict[str, TrainableLinearQuantWrapper]
    subgraph_type: str
    subgraph: Optional[Subgraph]

    @abstractmethod
    def bind(self) -> None:
        """创建可训练参数并向 ``TLQKernel`` 注册 listener。"""

    @abstractmethod
    def unbind(self) -> None:
        """训练收尾：解除伪量化监听，并将 Op 对模型的持久影响写入 ``self.subgraph``。

        由 Processor 在 ``load_best_params`` 与各 ``wrapper.unwrapper()`` **之后**调用。

        子类通常按以下顺序实现（无 subgraph 写入的 Op 可只做第 1 步）：

        1. **解除 listener**：从 ``TLQKernel`` 移除本 Op 注册的回调。
        2. **写入 subgraph**：把仍留在可训练参数里、且需落到子图结构上的影响写回
           ``self.subgraph`` 中的模块（例如 Smooth 将 act×s 融合到 source norm/linear）。

        """

    @property
    @abstractmethod
    def train_params(self) -> Dict[str, torch.Tensor]:
        """可训练参数（key → ``nn.Parameter``）；须在 ``bind`` 之后访问。"""

    @property
    def best_params(self) -> Optional[Dict[str, torch.Tensor]]:
        """训练期保存的最优可训练参数快照（``save_best_params`` 写入）。"""
        return self._best_params

    @torch.no_grad()
    def reset_params(self, params: Dict[str, torch.Tensor]) -> None:
        """将外部快照写回 ``train_params``。"""
        for key, param in self.train_params.items():
            value = params.get(key)
            if value is None:
                continue
            param.copy_(value.to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def save_best_params(self) -> None:
        """将当前 ``train_params`` 深拷贝到本 Op 内部 ``_best_params``（由 Trainer 在最优 loss 步调用）。"""
        snap: Dict[str, torch.Tensor] = {}
        for key, tensor in self.train_params.items():
            if isinstance(tensor, nn.Parameter):
                snap[key] = copy.deepcopy(tensor.data)
            else:
                snap[key] = copy.deepcopy(tensor)
        self._best_params = snap

    @torch.no_grad()
    def load_best_params(self) -> None:
        """finalize 前将 ``_best_params`` 写回 ``train_params``。"""
        if self._best_params is None:
            raise UnsupportedError(
                f"TLQOp {self.op_id!r} has no saved best params; call save_best_params during training"
            )
        self.reset_params(self._best_params)

    def release_cached_params(self) -> None:
        """Release checkpoint snapshots held after block finalize."""
        self._best_params = None


class LinearTLQOp(TLQOp):
    """Per-linear TLQ Op：直接绑定单个 ``TrainableLinearQuantWrapper``。"""

    layer_path: str

    def __init__(
        self,
        config: TLQOpConfig,
        *,
        layer_path: str,
        wrapper: TrainableLinearQuantWrapper,
    ) -> None:
        self.config = config
        self.layer_path = layer_path
        self.subgraph = None
        self.target_modules = {layer_path: wrapper}
        self.subgraph_type = "linear"
        self.op_id = f"{layer_path}.{config.type}"
        self._best_params: Optional[Dict[str, torch.Tensor]] = None


class SubgraphTLQOp(TLQOp):
    """Subgraph TLQ Op：通过 adapter 子图拓扑绑定一个或多个 wrapper。"""

    subgraph: Subgraph

    def __init__(
        self,
        config: TLQOpConfig,
        *,
        subgraph: Subgraph,
    ) -> None:
        self.config = config
        self.subgraph = subgraph
        self.target_modules = wrappers_from_subgraph(subgraph)
        self.subgraph_type = subgraph_type_name(subgraph)
        paths = "+".join(sorted(self.target_modules))
        self.op_id = f"{paths}.{config.type}"
        self._best_params: Optional[Dict[str, torch.Tensor]] = None


_tlq_op_factory = TypedFactory[TLQOp](config_base_class=TLQOpConfig)


def is_subgraph_op_config(op_config: TLQOpConfig) -> bool:
    """Subgraph ops require adapter subgraph configs (e.g. trainable_smooth)."""
    return hasattr(op_config, "enable_subgraph_type")


def operations_need_adapter_subgraph(operation_configs: Sequence[TLQOpConfig]) -> bool:
    """Return whether any configured op needs ``get_adapter_config_for_subgraph``."""
    return any(is_subgraph_op_config(cfg) for cfg in operation_configs)


def load_tlq_op_class(config: TLQOpConfig) -> Type[TLQOp]:
    """按 ``config.type`` 加载已注册的 TLQ Op 类（不实例化）。"""
    return load_plugin_component_class(TRAIN_OPERATION_ENTRY_GROUP, config.type)


def create_linear_tlq_op(
    config: TLQOpConfig,
    *,
    layer_path: str,
    wrapper: TrainableLinearQuantWrapper,
) -> TLQOp:
    """Create a per-linear TLQ op bound to one wrapped layer."""
    op_cls = load_tlq_op_class(config)
    return op_cls(config, layer_path=layer_path, wrapper=wrapper)


def create_subgraph_tlq_op(
    config: TLQOpConfig,
    *,
    subgraph: Subgraph,
) -> TLQOp:
    """Create a subgraph TLQ op bound to an adapter-resolved subgraph."""
    return _tlq_op_factory.create(config, subgraph=subgraph)


def registered_tlq_op_types() -> List[str]:
    return list_registered_plugin_types(TRAIN_OPERATION_ENTRY_GROUP)
