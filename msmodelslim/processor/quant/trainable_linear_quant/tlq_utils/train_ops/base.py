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

from ..op_subgraph import wrappers_from_subgraph
from ..wrapper import TrainableLinearQuantWrapper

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

    各 Op 实例由 Processor 在 block wrap 后划分 ``Subgraph`` 创建；
    target 模块为 ``TrainableLinearQuantWrapper``，由 ``wrappers_from_subgraph`` 解析。
    """

    SUPPORTED_SUBGRAPH_TYPES: ClassVar[Sequence[str]] = ()

    op_id: str
    config: TLQOpConfig
    subgraph: Subgraph
    target_modules: Dict[str, TrainableLinearQuantWrapper]
    subgraph_type: str

    @classmethod
    def enabled_subgraph_types(cls, config: TLQOpConfig) -> Sequence[str]:
        """``SUPPORTED_SUBGRAPH_TYPES`` 与 ``config.enable_subgraph_type`` 的交集；无后者则用全集。"""
        enabled = getattr(config, "enable_subgraph_type", None)
        if enabled is None:
            return cls.SUPPORTED_SUBGRAPH_TYPES
        enabled_set = set(enabled)
        return tuple(t for t in cls.SUPPORTED_SUBGRAPH_TYPES if t in enabled_set)

    def __init__(
        self,
        config: TLQOpConfig,
        subgraph: Subgraph,
    ) -> None:
        self.config = config
        self.subgraph = subgraph
        self.target_modules = wrappers_from_subgraph(subgraph)
        self.subgraph_type = subgraph_type_name(subgraph)
        paths = "+".join(sorted(self.target_modules))
        self.op_id = f"{paths}.{config.type}"
        self._best_params: Optional[Dict[str, torch.Tensor]] = None

    def init_params(self) -> None:
        """创建本 Op 的可训练参数；由子类 ``__init__`` 末尾调用。"""

    @abstractmethod
    def bind(self) -> None:
        """向 ``TLQKernel`` 注册 listener（``add_listeners``），并向相关 wrapper 注册 train_tensors 来源。"""

    @abstractmethod
    def unbind(self) -> None:
        """从 ``TLQKernel`` 移除 listener（``remove_listeners``）。"""

    @property
    @abstractmethod
    def train_params(self) -> Dict[str, torch.Tensor]:
        """可训练参数（key → ``nn.Parameter``），供 Wrapper 伪量化与快照使用。"""

    @property
    def best_params(self) -> Optional[Dict[str, torch.Tensor]]:
        """训练期保存的最优可训练参数快照（``save_best_params`` 写入）。"""
        return self._best_params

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
        for key, param in self.train_params.items():
            best = self._best_params.get(key)
            if best is None:
                continue
            param.copy_(best.to(device=param.device, dtype=param.dtype))

    def post_train_apply(self, block: nn.Module) -> Dict[str, torch.Tensor]:
        """unwrap 之后调用；从已 commit 的 ``train_params`` 做融合，``block`` 供子类定位模块。"""
        _ = block
        return {}


_tlq_op_factory = TypedFactory[TLQOp](config_base_class=TLQOpConfig)


def load_tlq_op_class(config: TLQOpConfig) -> Type[TLQOp]:
    """按 ``config.type`` 加载已注册的 TLQ Op 类（不实例化）。"""
    return load_plugin_component_class(TRAIN_OPERATION_ENTRY_GROUP, config.type)


def create_tlq_op(
    config: TLQOpConfig,
    *,
    subgraph: Subgraph,
) -> TLQOp:
    """按 ``config.type`` 创建 TLQ Op；``subgraph`` 须在 block wrap 之后构建。"""
    return _tlq_op_factory.create(config, subgraph=subgraph)


def registered_tlq_op_types() -> List[str]:
    return list_registered_plugin_types(TRAIN_OPERATION_ENTRY_GROUP)
