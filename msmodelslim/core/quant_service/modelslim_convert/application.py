#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
ConvertApplication：离线权重转换编排入口（convert_design.md §7）。

流水线（固定顺序，不经过 quant_service / runner 旁路）：
  1. CheckpointReader.read_catalog — 仅从 index 建 catalog
  2. PreprocessExecutor — preprocess_rules 结构变换
  3. VirtualModelTreeBuilder — module_rules 建虚拟 nn.Module 树
  4. DefaultIRTaskBuilder — convert_rules 枚举 IRTask
  5. IRRouter.resolve — 为每个任务解析 IR 边链
  6. ConvertExecutor — lazy_init + processor/convert 链
  7. SaveProcessorAdapter — processor/save → format 落盘
"""

from __future__ import annotations

import time

from tqdm import tqdm

from msmodelslim.core.quant_service.modelslim_convert.report import ConvertReport
from msmodelslim.core.convert.config import ConvertConfig
from msmodelslim.core.convert.device import resolve_worker_device
from msmodelslim.core.convert.protocol import ConvertContext
from msmodelslim.core.convert.router import IRRouter
from msmodelslim.core.convert.tasks import RoutedTask
from msmodelslim.utils.logging import get_logger, logger_setter

logger = get_logger()


@logger_setter(prefix="msmodelslim.core.quant_service.modelslim_convert")
class ConvertApplication:
    """
    依赖注入式编排器：各阶段实现由 factory 组装，本类只负责阶段顺序与上下文传递。

    Attributes:
        _reader_factory: ``(model_path) -> ICheckpointReader``
        _preprocess / _tree_builder / _task_builder / _executor / _save_adapter: 各阶段执行器
        _router: 路由解析（dry-run 与 executor 内 transform 共用同一 IRRouter 实例）
    """

    def __init__(
        self,
        checkpoint_reader_factory,
        preprocess_executor,
        tree_builder,
        task_builder,
        executor,
        save_adapter,
        router: IRRouter | None = None,
    ) -> None:
        self._reader_factory = checkpoint_reader_factory
        self._preprocess = preprocess_executor
        self._tree_builder = tree_builder
        self._task_builder = task_builder
        self._executor = executor
        self._save_adapter = save_adapter
        self._router = router or IRRouter.default()

    def run(self, config: ConvertConfig) -> None:
        """执行一次完整 convert 任务；``config.dry_run`` 时仅规划路由并写 report。"""
        pipeline_t0 = time.perf_counter()
        context = ConvertContext(config=config, report=ConvertReport())
        # process 后端固定 CPU（多进程突破 GIL）；thread 后端可解析到 NPU。
        if config.parallel.worker_backend == "process":
            context.resolved_worker_device = "cpu"
        else:
            context.resolved_worker_device = resolve_worker_device(config.parallel.worker_device)
        reader = self._reader_factory(config.model_path)
        context.reader = reader
        logger.info(
            "Convert backend=%s, device=%s",
            config.parallel.worker_backend,
            context.resolved_worker_device,
        )

        phase_t0 = time.perf_counter()
        with tqdm(total=1, desc="read checkpoint index") as pbar:
            raw_catalog = reader.read_catalog()
            pbar.update(1)
        logger.info("Convert phase timing: read_index=%.2fs", time.perf_counter() - phase_t0)

        phase_t0 = time.perf_counter()
        catalog_result = self._preprocess.run(context, raw_catalog, config.preprocess_rules)
        context.preprocess_result = catalog_result
        context.catalog = catalog_result.catalog
        logger.info("Convert phase timing: preprocess=%.2fs", time.perf_counter() - phase_t0)

        phase_t0 = time.perf_counter()
        with tqdm(total=1, desc="build virtual module tree") as pbar:
            tree = self._tree_builder.build(context, catalog_result.catalog)
            pbar.update(1)
        context.virtual_tree = tree
        context.report.dump_tree_summary(tree)
        logger.info("Convert phase timing: build_tree=%.2fs", time.perf_counter() - phase_t0)

        phase_t0 = time.perf_counter()
        with tqdm(total=1, desc="build IR tasks") as pbar:
            ir_tasks = self._task_builder.build(context, tree, catalog_result.catalog)
            pbar.update(1)
        logger.info(
            "Convert phase timing: build_tasks=%.2fs (ir_tasks=%d)",
            time.perf_counter() - phase_t0,
            len(ir_tasks),
        )

        phase_t0 = time.perf_counter()
        routed: list[RoutedTask] = []
        for task in tqdm(ir_tasks, desc="route IR tasks", leave=False):
            edges = self._router.resolve(
                task.source_ir.kind,
                task.target_ir,
                task.route_constraints,
            )
            route_names = [task.source_ir.kind] + [e.dst_ir for e in edges]
            loss = "lossy" if any(e.loss_level.value == "lossy" for e in edges) else "lossless"
            context.report.record_route(task, route_names, loss)
            routed.append(RoutedTask(task=task, route=edges, route_ir_names=route_names))
        logger.info(
            "Convert phase timing: route_tasks=%.2fs (routed=%d)",
            time.perf_counter() - phase_t0,
            len(routed),
        )

        if config.dry_run:
            logger.info("dry_run: %d IR tasks planned", len(ir_tasks))
            context.report.write(context.save_path / "convert_report.json")
            return

        phase_t0 = time.perf_counter()
        for result in self._executor.run(context, routed):
            context.report.record_layer_result(result)
            _replace_submodule(tree, result.module_path, result.resolve_module())
        logger.info("Convert phase timing: convert_ir=%.2fs", time.perf_counter() - phase_t0)

        phase_t0 = time.perf_counter()
        with tqdm(total=1, desc="save checkpoint") as pbar:
            self._save_adapter.save(context, tree, catalog_result.restore_plan)
            pbar.update(1)
        logger.info("Convert phase timing: save_checkpoint=%.2fs", time.perf_counter() - phase_t0)
        context.report.write(context.save_path / "convert_report.json")
        logger.info(
            "Convert finished in %.2fs; report at %s",
            time.perf_counter() - pipeline_t0,
            context.save_path / "convert_report.json",
        )


def _replace_submodule(root, path: str, module) -> None:
    """将 IR 转换后的子模块写回虚拟树（供 SaveProcessor 遍历）。"""
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)
