#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
convert_report.json 收集器（convert_design.md §12）。

记录预处理、路由规划、逐层转换结果及虚拟树摘要，便于 dry-run 审计与线上排障。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from torch import nn

from msmodelslim.core.convert.protocol import IConvertReport
from msmodelslim.core.convert.tasks import IRResult, IRTask
from msmodelslim.core.convert.types import IRKind


@dataclass
class ConvertReportData:
    """报告 JSON 顶层结构。"""

    preprocess: list[dict[str, Any]] = field(default_factory=list)
    routes: list[dict[str, Any]] = field(default_factory=list)
    layers: list[dict[str, Any]] = field(default_factory=list)
    tree_summary: dict[str, Any] = field(default_factory=dict)


class ConvertReport(IConvertReport):
    """内存聚合 + 一次性写入 ``save_path/convert_report.json``。"""

    def __init__(self) -> None:
        self._data = ConvertReportData()

    def record_preprocess(self, rule_id: str, details: dict[str, Any]) -> None:
        self._data.preprocess.append({"rule_id": rule_id, **details})

    def record_route(self, task: IRTask, route_ir_names: list[IRKind], loss_level: str) -> None:
        self._data.routes.append(
            {
                "layer": task.module_path,
                "src_ir": task.source_ir.kind.value,
                "dst_ir": task.target_ir.value,
                "route": [k.value for k in route_ir_names],
                "loss_level": loss_level,
            },
        )

    def record_layer_result(self, result: IRResult) -> None:
        self._data.layers.append(
            {
                "layer": result.module_path,
                "final_ir": result.final_ir.value,
                "route": [k.value for k in result.route_ir_names],
                "loss_level": result.loss_level,
            },
        )

    def dump_tree_summary(self, root: nn.Module) -> None:
        """虚拟树模块列表（最多 500 条，避免 report 过大）。"""
        modules = []
        for name, mod in root.named_modules():
            if name == "":
                continue
            entry: dict[str, Any] = {"name": name, "type": type(mod).__name__}
            if hasattr(mod, "source_ir"):
                entry["source_ir"] = mod.source_ir.kind.value
            if hasattr(mod, "target_ir") and mod.target_ir is not None:
                entry["target_ir"] = mod.target_ir.value
            modules.append(entry)
        self._data.tree_summary = {"module_count": len(modules), "modules": modules[:500]}

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self._data), indent=2), encoding="utf-8")
