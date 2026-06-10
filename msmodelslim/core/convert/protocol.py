#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
离线权重转换（msmodelslim convert）领域协议定义。

本文件只做一件事：定义“阶段接口”和“阶段之间共享的数据契约”，不包含具体实现。
你可以把它看成 convert 子系统的“接口说明书 + 数据流规范”。

设计目标：
1. 让 app 层编排器（ConvertApplication）只依赖抽象接口，而不依赖具体实现类。
2. 让不同实现（reader / preprocess / executor / save）可替换、可测试。
3. 把“输入是什么、输出是什么、阶段间怎么交接”写清楚，减少隐式约定。

重要约束（由 router 注册阶段强制校验）：
- convert 专用 Processor 必须是离线数据无关型，
  即 ``requires_forward=False`` 且 ``requires_calibration=False``。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, Protocol, runtime_checkable

from torch import nn

from msmodelslim.core.convert.catalog import PreprocessResult, TensorCatalog
from msmodelslim.core.convert.config import ConvertConfig, WeightMappingRule
from msmodelslim.core.convert.reader_protocol import ICheckpointReader
from msmodelslim.core.convert.tasks import IRResult, IRTask, RoutedTask
from msmodelslim.core.convert.types import IRKind


class ConvertContext:
    """
    单次 convert 运行的可变上下文（全流程共享的“运行时状态”）。

    这个对象贯穿整个流水线：
    CLI/Fatory 创建后，Preprocess / TreeBuilder / TaskBuilder / Executor / Save
    都会在它上面读写各自阶段的中间结果。

    字段说明：
    - config: ``ConvertConfig``
      本次任务的静态配置（路径、规则、并行参数、目标格式等）。
    - model_path / save_path: ``Path``
      源 checkpoint 目录与输出目录（从 config 预解析为 Path）。
    - reader: ``ICheckpointReader | None``
      读盘器，负责 index/header/tensor 读取。
    - virtual_tree: ``nn.Module | None``
      虚拟模块树（不做 forward）；executor 会把转换后的模块写回此树。
    - preprocess_result: ``PreprocessResult | None``
      预处理结果，含目录改写与 DependencyMap。
    - catalog: ``TensorCatalog | None``
      当前有效“权重目录”（一般为 preprocess 后目录）。
    """

    def __init__(
        self,
        config: ConvertConfig,
        reader: ICheckpointReader | None = None,
    ) -> None:
        self.config = config
        self.model_path = Path(config.model_path)
        self.save_path = Path(config.save_path)
        self.reader = reader
        self.virtual_tree: nn.Module | None = None
        self.preprocess_result: PreprocessResult | None = None
        self.catalog: TensorCatalog | None = None
        # resolve_worker_device(config.parallel.worker_device) 的结果；executor / processor 共用。
        # worker_backend=process 时固定为 "cpu"。
        self.resolved_worker_device: str = "cpu"


class IPreprocessExecutor(ABC):
    """
    预处理执行接口：对 catalog 应用 preprocess 规则并产出后续阶段可直接消费的结果。

    输出 ``PreprocessResult``，通常包含：
    - 预处理后的逻辑目录（catalog）
    - DependencyMap（任务分组、逆向加载映射等）
    """

    @abstractmethod
    def run(
        self,
        context: ConvertContext,
        raw_catalog: TensorCatalog,
        rules: list[WeightMappingRule],
    ) -> PreprocessResult:
        pass


class IVirtualModelTreeBuilder(ABC):
    """
    虚拟模块树构建接口。

    输入:
    - preprocess 后目录
    - module_rules / policy / reader

    输出:
    - 懒加载的虚拟 ``nn.Module`` 树（ModelFreeLinear / PassthroughModule 等）
    """

    @abstractmethod
    def build(self, context: ConvertContext, catalog: TensorCatalog) -> nn.Module:
        pass


class IRTaskBuilder(ABC):
    """
    IR 任务构建接口。

    从虚拟树中枚举“需要转换的层”，并结合 convert_rules 生成 ``IRTask`` 列表。
    """

    @abstractmethod
    def build(
        self,
        context: ConvertContext,
        tree: nn.Module,
        catalog: TensorCatalog,
    ) -> list[IRTask]:
        pass


@runtime_checkable
class IIRTransformProcessor(Protocol):
    """
    IR 变换处理器协议（路由图中的“一条有向边”）。

    语义：
    - 一个 processor = 一种 ``src_ir -> dst_ir`` 的转换能力；
    - 例如 ``FP8_BLOCK -> FLOAT``、``FLOAT -> W8A8_MXFP8``。

    字段约定：
    - name: 处理器唯一名称（注册和检索使用）
    - src_ir / dst_ir: 源/目标 IR 类型标签
    - requires_forward / requires_calibration:
      convert 场景必须为 False（否则 router 拒绝注册）
    - loss_level: 转换损失等级（lossy / lossless 等）

    transform 约定：
    - 输入为可转换模块（通常已 lazy_init 完成）；
    - 返回转换后的模块（可原地改，也可返回新对象）；
    - 不应依赖运行时样本数据（forward/calibration 数据）。
    """

    name: str
    src_ir: IRKind
    dst_ir: IRKind
    requires_forward: bool
    requires_calibration: bool
    loss_level: str

    def transform(self, module: nn.Module, context: ConvertContext) -> nn.Module:
        """
        执行单步 IR 变换。

        参数:
            module: 当前层模块（通常为虚拟层或中间转换产物）
            context: 本次运行上下文（可用于读取配置/reader）

        返回:
            转换后的模块（目标 IR 形态）
        """
        pass


class IConvertExecutor(ABC):
    """
    转换执行器接口：调度并执行已完成路由的任务列表（可并行）。

    为何返回 ``Iterator[IRResult]``：
    - 支持流式消费结果（边执行边汇报/边写回）；
    - 降低一次性聚合所有结果的内存压力；
    - 出错时可更早暴露并中止流程。

    典型调用方：
    - ``ConvertApplication.run`` 中：
      ``for result in executor.run(context, routed_tasks): ...``
    """

    @abstractmethod
    def run(
        self,
        context: ConvertContext,
        routed_tasks: list[RoutedTask],
    ) -> Iterator[IRResult]:
        pass


class ISaveProcessorAdapter(ABC):
    """
    保存适配接口：把虚拟树导出到目标权重格式。

    目的：
    - 复用现有 SaveProcessor / format writer，而不是重复实现写盘逻辑。
    - 根据 ``dst_format`` 选择具体保存后端（如 AscendV1 / HF 等）。

    注意：
    - convert 侧只关心“给我一棵最终树，把它写出去”；
    - 具体文件布局、分片策略、附加元信息由保存后端负责。
    """

    @abstractmethod
    def save(
        self,
        context: ConvertContext,
        tree: nn.Module,
    ) -> None:
        pass
