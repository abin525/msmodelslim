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
from typing import Any, Iterator, Protocol, runtime_checkable

from torch import nn

from msmodelslim.core.convert.catalog import PreprocessResult, TensorCatalog
from msmodelslim.core.convert.config import ConvertConfig, WeightMappingRule
from msmodelslim.core.convert.edges import RouteConstraints, TransformEdge
from msmodelslim.core.convert.tasks import IRResult, IRTask, RoutedTask
from msmodelslim.core.convert.types import IRKind, SourceIR


class ConvertContext:
    """
    单次 convert 运行的可变上下文（全流程共享的“运行时状态”）。

    这个对象贯穿整个流水线：
    CLI/Fatory 创建后，Preprocess / TreeBuilder / TaskBuilder / Executor / Save
    都会在它上面读写各自阶段的中间结果。

    字段说明：
    - config: ``ConvertConfig``
      本次任务的静态配置（路径、规则、并行参数、目标格式等）。
    - report: ``IConvertReport``
      报告采集器，记录预处理摘要、路由结果、每层转换结果并最终落盘。
    - model_path / save_path: ``Path``
      源 checkpoint 目录与输出目录（从 config 预解析为 Path）。
    - reader: ``ICheckpointReader | None``
      读盘器，负责 index/header/tensor 读取。
    - virtual_tree: ``nn.Module | None``
      虚拟模块树（不做 forward）；executor 会把转换后的模块写回此树。
    - preprocess_result: ``PreprocessResult | None``
      预处理结果，含目录改写、restore_plan、DependencyMap。
    - catalog: ``TensorCatalog | None``
      当前有效“权重目录”（一般为 preprocess 后目录）。
    """

    def __init__(
        self,
        config: ConvertConfig,
        report: IConvertReport | None = None,
        reader: ICheckpointReader | None = None,
    ) -> None:
        self.config = config
        self.report = report or NullConvertReport()
        self.model_path = Path(config.model_path)
        self.save_path = Path(config.save_path)
        self.reader = reader
        self.virtual_tree: nn.Module | None = None
        self.preprocess_result: PreprocessResult | None = None
        self.catalog: TensorCatalog | None = None
        # resolve_worker_device(config.parallel.worker_device) 的结果；executor / processor 共用。
        # worker_backend=process 时固定为 "cpu"。
        self.resolved_worker_device: str = "cpu"


class IConvertReport(ABC):
    """
    convert 报告采集接口。

    目标：统一产出结构化 `convert_report.json`，便于 dry-run 审核与线上排障。
    """

    @abstractmethod
    def record_preprocess(self, rule_id: str, details: dict[str, Any]) -> None:
        """记录一条 preprocess rule 的执行摘要（如 added/removed 等统计信息）。"""
        ...

    @abstractmethod
    def record_route(self, task: IRTask, route_ir_names: list[IRKind], loss_level: str) -> None:
        """记录某个 IRTask 的路由规划结果（src->...->dst）与有损/无损标记。"""
        ...

    @abstractmethod
    def record_layer_result(self, result: IRResult) -> None:
        """记录单层任务执行结果（最终 IR、最终模块、实际路由）。"""
        ...

    @abstractmethod
    def dump_tree_summary(self, root: nn.Module) -> None:
        """记录虚拟树摘要（模块数量、模块类型分布、关键路径等）。"""
        ...

    @abstractmethod
    def write(self, path: Path) -> None:
        """将累计结果写入 JSON 文件。"""
        ...


class NullConvertReport(IConvertReport):
    """
    空实现报告器（No-Op）。

    用途：
    - 单元测试中避免真实落盘；
    - 不关心报告内容的场景；
    - 作为 ConvertContext 的默认 report，避免调用处判空。
    """

    def record_preprocess(self, rule_id: str, details: dict[str, Any]) -> None:
        pass

    def record_route(self, task: IRTask, route_ir_names: list[IRKind], loss_level: str) -> None:
        pass

    def record_layer_result(self, result: IRResult) -> None:
        pass

    def dump_tree_summary(self, root: nn.Module) -> None:
        pass

    def write(self, path: Path) -> None:
        pass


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
        ...

    @abstractmethod
    def read_catalog(self) -> TensorCatalog:
        """
        构建权重目录（TensorCatalog）。

        实现可选择“仅 index 快速构建”或“携带部分 header 信息”。
        """
        ...

    @abstractmethod
    def read_header(self, key: str) -> tuple[str, tuple[int, ...]]:
        """
        读取单个 tensor 的头信息（不加载真实 tensor 数据）。

        返回:
            (dtype_name, shape)
        """
        ...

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
        ...

    @abstractmethod
    def read_model_config(self) -> dict[str, Any]:
        """
        读取模型配置（如 config.json）。

        用于提供 preprocess/processor 所需的上下文参数（例如 num_experts、block_size）。
        """
        ...


class IPreprocessPlanner(ABC):
    """
    预处理规划接口（只规划，不执行）。

    作用：
    - 输入原始权重目录 + preprocess 规则；
    - 输出“如果执行规则，将得到什么目录/依赖关系”的逻辑结果；
    - 不涉及磁盘写入和 tensor 数值变换。

    典型用途：
    - dry-run 预演；
    - 规则调试与可视化审计。
    """

    @abstractmethod
    def build(
        self,
        catalog: TensorCatalog,
        rules: list[WeightMappingRule],
    ) -> PreprocessResult:
        ...


class IPreprocessExecutor(ABC):
    """
    预处理执行接口（真实流程使用）。

    与 Planner 的区别：
    - Planner: 偏“推演/规划”；
    - Executor: 偏“执行/产出可被后续阶段直接消费的结果”。

    输出 ``PreprocessResult``，通常包含：
    - 预处理后的逻辑目录（catalog）
    - restore_plan（未来可能用于逆变换/合并）
    - DependencyMap（任务分组、逆向加载映射等）
    """

    @abstractmethod
    def run(
        self,
        context: ConvertContext,
        raw_catalog: TensorCatalog,
        rules: list[WeightMappingRule],
    ) -> PreprocessResult:
        ...
   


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
        ...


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
        ...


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
            context: 本次运行上下文（可用于读取配置/reader/report）

        返回:
            转换后的模块（目标 IR 形态）
        """
        ...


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
        ...
 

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
        restore_plan: list[Any] | None = None,
    ) -> None:
        ...
