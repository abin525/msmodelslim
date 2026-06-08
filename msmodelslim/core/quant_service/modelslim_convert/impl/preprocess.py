#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
PreprocessExecutor（convert_design.md §6）。

职责：对原始 ``TensorCatalog`` 应用 ``preprocess_rules``，仅做结构变换（rename / split 等），
不做数值量化。输出供虚拟树使用的逻辑 catalog、``restore_plan`` 与 ``DependencyMap``。
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from msmodelslim.core.quant_service.modelslim_convert.weight_mapping.ops import apply_preprocess_ops
from msmodelslim.core.convert.catalog import PreprocessResult, TensorCatalog, TensorEntry, build_dependency_map
from msmodelslim.core.convert.config import WeightMappingRule
from msmodelslim.core.convert.protocol import ConvertContext, IPreprocessExecutor
from msmodelslim.utils.logging import get_logger

logger = get_logger()


class PreprocessExecutor(IPreprocessExecutor):
    """顺序应用每条 ``WeightMappingRule``，并汇总依赖图。"""

    def run(
        self,
        context: ConvertContext,
        raw_catalog: TensorCatalog,
        rules: list[WeightMappingRule],
    ) -> PreprocessResult:
        # 深拷贝 catalog，避免修改 reader 侧缓存
        catalog = TensorCatalog()
        for key, entry in tqdm(raw_catalog.items(), desc="preprocess copy catalog", leave=False):
            catalog.add(
                TensorEntry(
                    key=key,
                    shard=entry.shard,
                    dtype=entry.dtype,
                    shape=entry.shape,
                    meta=dict(entry.meta),
                ),
            )

        num_experts = _resolve_num_experts(context)
        restore_plan = []

        for rule in tqdm(rules, desc="preprocess rules"):
            result = apply_preprocess_ops(catalog, rule, num_experts=num_experts)
            restore_plan.extend(result.restore_rules)
            context.report.record_preprocess(
                rule.id,
                {
                    "ops": [op.type for op in rule.ops],
                    "added": len(result.added_keys),
                    "removed": len(result.removed_keys),
                },
            )

        dep_map = build_dependency_map(catalog.to_weight_map(), rules, catalog=catalog)
        logger.info(
            "Preprocess done: %d catalog keys, %d restore rules",
            len(catalog),
            len(restore_plan),
        )
        return PreprocessResult(
            catalog=catalog,
            restore_plan=restore_plan,
            dependency_map=dep_map,
            applied_rules=[r.id for r in rules],
        )


def _resolve_num_experts(context: ConvertContext) -> int:
    """
    ``split_fused_gate_up`` 所需专家数：优先 config.json，其次 policy.num_experts，默认 256。
    """
    cfg_path = Path(context.config.model_path) / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for candidate in (
            cfg.get("num_experts"),
            (cfg.get("text_config") or {}).get("num_experts"),
            (cfg.get("language_config") or {}).get("num_experts"),
        ):
            if candidate is not None:
                return int(candidate)
    if context.config.policy.num_experts is not None:
        return int(context.config.policy.num_experts)
    return 256
