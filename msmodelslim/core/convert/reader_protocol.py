#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
离线 checkpoint 读取协议（独立于 tasks/protocol 编排层，避免循环导入）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from msmodelslim.core.convert.catalog import TensorCatalog


class ICheckpointReader(ABC):
    """
    离线 checkpoint 读取协议（不依赖模型 forward）。

    职责边界：
    - 负责“如何从磁盘读取 index/header/tensor”；
    - 不负责规则匹配、路由、转换、保存等业务决策。

    典型实现位于 ``infra/io``，本接口是 convert 领域层对读盘能力的契约。
    """

    @abstractmethod
    def read_weight_map(self) -> dict[str, str]:
        """
        读取原始索引映射。

        返回:
            dict[tensor_key, shard_path]
        """
        pass

    @abstractmethod
    def read_catalog(self) -> TensorCatalog:
        """
        构建权重目录（TensorCatalog）。

        实现可选择“仅 index 快速构建”或“携带部分 header 信息”。
        """
        pass

    @abstractmethod
    def read_header(self, key: str) -> tuple[str, tuple[int, ...]]:
        """
        读取单个 tensor 的头信息（不加载真实 tensor 数据）。

        返回:
            (dtype_name, shape)
        """
        pass

    @abstractmethod
    def load_tensors(
        self,
        inverse_weight_map: dict[str, list[str] | None],
        device: str = "cpu",
    ) -> dict[str, Any]:
        """
        按任务加载 tensor 数据。

        参数:
            inverse_weight_map:
                dict[shard_path, list[tensor_key] | None]
                - list 为具体要加载的 key 列表
                - None 表示该 shard 全量加载（由实现决定是否支持）
            device:
                目标设备（通常为 "cpu"）

        返回:
            dict[tensor_key, tensor]
        """
        pass

    @abstractmethod
    def read_model_config(self) -> dict[str, Any]:
        """
        读取模型配置（如 config.json）。

        用于提供 preprocess/processor 所需的上下文参数（例如 num_experts、block_size）。
        """
        pass
