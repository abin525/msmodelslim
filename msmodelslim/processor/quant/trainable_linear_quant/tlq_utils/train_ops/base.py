#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""可训练 TLQ Op 基类、配置与工厂。"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Type

import torch
from pydantic import Field
from torch import nn

from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.plugin import TypedConfig, TypedFactory
from msmodelslim.utils.plugin.plugin_utils import list_registered_plugin_types, load_plugin_component_class

from ..op_install import TLQOpInstallSpec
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

    各 Op 实例由 Processor 划分 ``TLQOpInstallSpec`` 后创建。
    子类声明 ``SUPPORTED_SUBGRAPH_TYPES`` 作为支持的子图类型全集；
    外层安装时调用 ``enabled_subgraph_types(config)`` 得到实际启用类型。
    """

    SUPPORTED_SUBGRAPH_TYPES: ClassVar[Sequence[str]] = ()

    op_id: str
    config: TLQOpConfig
    op_install: TLQOpInstallSpec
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
        op_install: TLQOpInstallSpec,
        **kwargs: Any,
    ) -> None:
        if not op_install.target_modules:
            raise UnsupportedError("TLQOp requires non-empty op_install.target_modules")
        self.config = config
        self.op_install = op_install
        self.target_modules = op_install.target_modules
        self.subgraph_type = op_install.subgraph_type
        paths = "+".join(sorted(op_install.target_modules))
        self.op_id = f"{paths}.{config.type}"

    def init_params(self) -> None:
        """创建本 Op 的可训练参数；由子类 ``__init__`` 末尾调用。"""

    @abstractmethod
    def bind(self) -> None:
        """向 ``TLQKernel`` 注册 listener，并向相关 wrapper 注册 train_tensors 来源。"""

    @abstractmethod
    def unbind(self) -> None:
        """从 ``TLQKernel`` 移除 listener。"""

    @property
    @abstractmethod
    def train_params(self) -> Dict[str, torch.Tensor]:
        """可训练参数（key → ``nn.Parameter``），供 Wrapper 伪量化与快照使用。"""

    @torch.no_grad()
    def load_block_best_params(
        self,
        block_best_params: Dict[str, Dict[str, torch.Tensor]],
    ) -> None:
        """finalize 前由 Processor 调用：将 block 级最优 snapshot 写回本 Op ``train_params``。"""
        pending = set(self.train_params)
        for path in self.target_modules:
            layer_bp = block_best_params.get(path)
            if not layer_bp:
                continue
            for key in list(pending):
                if key not in layer_bp:
                    continue
                param = self.train_params[key]
                best = layer_bp[key]
                param.copy_(best.to(device=param.device, dtype=param.dtype))
                pending.discard(key)
            if not pending:
                return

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
    op_install: TLQOpInstallSpec,
    adapter: Any = None,
) -> TLQOp:
    """按 ``config.type`` 创建 TLQ Op；``op_install`` 划分由 Processor 负责。"""
    return _tlq_op_factory.create(config, op_install=op_install, adapter=adapter)


def registered_tlq_op_types() -> List[str]:
    return list_registered_plugin_types(TRAIN_OPERATION_ENTRY_GROUP)
