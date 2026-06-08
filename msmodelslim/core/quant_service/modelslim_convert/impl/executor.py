#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
ConvertExecutor（convert_design.md §10）。

对每个已路由的 IRTask：
  1. ``ModelFreeModule.lazy_init`` 加载源权重；
  2. 按 ``RoutedTask.route`` 顺序调用 ``IIRTransformProcessor.transform``；
  3. 返回 ``IRResult`` 供 Application 写回虚拟树。

并行策略：
  - ``task_granularity=dependency_group``：共享 ``fused_from`` 的任务同组，减少重复读盘；
  - ``max_workers``：组内线程池（CPU 变换，受 GIL 限制）；
  - ``max_inflight_bytes``：组内并发任务的粗粒度内存上限。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

from tqdm import tqdm

from msmodelslim.core.quant_service.modelslim_convert.virtual_module import ModelFreeModule
from msmodelslim.core.convert.catalog import DependencyMap, TensorCatalog
from msmodelslim.core.convert.protocol import ConvertContext, IConvertExecutor
from msmodelslim.core.convert.router import IRRouter
from msmodelslim.core.convert.tasks import IRResult, IRTask, RoutedTask
from msmodelslim.utils.logging import get_logger

logger = get_logger()


def _estimate_task_bytes(task: IRTask, catalog: TensorCatalog | None) -> int:
    """按 float16 粗算单任务权重大小，用于 ``max_inflight_bytes`` 限流。"""
    total = 0
    for ref in task.tensor_bindings.values():
        shape = ref.shape
        if not shape and catalog is not None:
            entry = catalog.get(ref.key)
            shape = entry.shape if entry else ()
        if shape:
            n = 1
            for d in shape:
                n *= int(d)
            total += n * 2
    return max(total, 1)


def _group_key(task: IRTask, dep_map: DependencyMap) -> str:
    """依赖组键：同一 fused 源上的 expert 任务落入同一组。"""
    deps: set[str] = set()
    for ref in task.tensor_bindings.values():
        deps.update(dep_map.dependencies_of(ref.key))
        if ref.meta.get("fused_from"):
            deps.add(ref.meta["fused_from"])
    return "|".join(sorted(deps)) if deps else task.module_path


def _schedule_groups(routed_tasks: list[RoutedTask], dep_map: DependencyMap) -> list[list[RoutedTask]]:
    buckets: dict[str, list[RoutedTask]] = {}
    for rt in routed_tasks:
        buckets.setdefault(_group_key(rt.task, dep_map), []).append(rt)
    return list(buckets.values())


class ConvertExecutor(IConvertExecutor):
    def __init__(self, router: IRRouter | None = None) -> None:
        self._router = router or IRRouter.default()

    def run(
        self,
        context: ConvertContext,
        routed_tasks: list[RoutedTask],
    ) -> Iterator[IRResult]:
        parallel = context.config.parallel
        dep_map = (
            context.preprocess_result.dependency_map
            if context.preprocess_result is not None
            else DependencyMap()
        )
        catalog = context.catalog

        groups = (
            [[rt] for rt in routed_tasks]
            if parallel.task_granularity == "ir_task"
            else _schedule_groups(routed_tasks, dep_map)
        )
        logger.info(
            "Convert schedule: %d IR tasks, %d groups, max_workers=%d",
            len(routed_tasks),
            len(groups),
            parallel.max_workers,
        )

        max_workers = max(1, parallel.max_workers)
        budget = parallel.max_inflight_bytes
        pbar = tqdm(total=len(routed_tasks), desc="convert ir tasks")

        for group in groups:
            if max_workers <= 1:
                for rt in group:
                    yield self._run_one(context, rt)
                    pbar.update(1)
                continue

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                pending: list[tuple[int, object]] = []
                submitted = completed = 0
                while completed < len(group):
                    while submitted < len(group) and len(pending) < max_workers:
                        if budget is not None and pending:
                            used = sum(e for e, _ in pending)
                            est = _estimate_task_bytes(group[submitted].task, catalog)
                            if used + est > budget:
                                break
                        rt = group[submitted]
                        est = _estimate_task_bytes(rt.task, catalog)
                        pending.append((est, pool.submit(self._run_one, context, rt)))
                        submitted += 1
                    if not pending:
                        break
                    est, fut = pending.pop(0)
                    yield fut.result()
                    completed += 1
                    pbar.update(1)

        pbar.close()

    def _run_one(self, context: ConvertContext, routed: RoutedTask) -> IRResult:
        tree = context.virtual_tree
        assert tree is not None
        mod = tree.get_submodule(routed.task.module_path)
        if isinstance(mod, ModelFreeModule) and not mod.lazy_initialized:
            assert context.reader is not None
            mod.lazy_init(context.reader, device=context.config.parallel.worker_device)

        current = mod
        for edge in routed.route:
            current = self._router.get_processor(edge.processor_name).transform(current, context)

        loss = "lossy" if any(e.loss_level.value == "lossy" for e in routed.route) else "lossless"
        return IRResult(
            module_path=routed.task.module_path,
            final_ir=routed.task.target_ir,
            module=current,
            route_ir_names=routed.route_ir_names,
            loss_level=loss,
        )
