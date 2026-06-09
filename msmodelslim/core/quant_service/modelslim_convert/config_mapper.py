#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
将 ``apiversion: modelslim_convert`` 的 spec 映射为 ``ConvertConfig``。

新 YAML spec 字段：
  - preprocess: rename / convert（chunk、merge）
  - linears: 匹配线性层并指定 target IR 与 route
  - save: 落盘格式（ascend_v1 等）
  - parallel / policy: 并行与策略参数
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from msmodelslim.core.convert.config import (
    ConvertConfig,
    ConvertDefaults,
    ConvertPolicy,
    ConvertRule,
    ModuleRule,
    ParallelConfig,
    WeightMappingRule,
    WeightOpConfig,
)
from msmodelslim.core.convert.types import IRKind


class RenamePattern(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_: str = Field(alias="from")
    to: str


class RenamePreprocessConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["rename"] = "rename"
    patterns: list[RenamePattern] = Field(default_factory=list)


class ConvertOpConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    dim: int | None = None
    projections: list[str] | None = None


class ConvertPreprocessConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["convert"] = "convert"
    source: list[str] = Field(default_factory=list)
    target: list[str] = Field(default_factory=list)
    ops: list[ConvertOpConfig] = Field(default_factory=list)


class LinearConvertConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match: list[str] = Field(default_factory=list)
    target: IRKind
    route: list[IRKind] | Literal["auto"] = "auto"


class SaveConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str = "ascend_v1"
    part_file_size: int = 4


class ParallelSpecConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    workers: int = 1
    max_inflight_bytes: int | None = None
    prefetch_tasks: int = 2
    task_granularity: Literal["ir_task", "dependency_group"] = "dependency_group"
    # thread: 组内线程池（受 GIL 限制）；process: 组间多进程，纯 CPU 计算并行
    backend: Literal["thread", "process"] = "process"
    # process 模式下单个 dependency group 内的线程数；None 时与 workers 相同
    intra_group_workers: int | None = None
    # 单组最大任务数；超过则拆成多个子组分散到不同进程，缓解 MoE 大组拖尾
    max_group_size: int | None = None
    shard_cache_size: int = 1
    # 仅 thread 后端 + NPU 时生效
    worker_device: str = "cpu"
    npu_max_workers: int = 1


class ModelslimConvertServiceConfig(BaseModel):
    """modelslim_convert quant_service 的 spec 结构。"""

    model_config = ConfigDict(extra="allow")

    preprocess: list[dict[str, Any]] = Field(default_factory=list)
    linears: list[LinearConvertConfig] = Field(default_factory=list)
    save: list[SaveConfig] = Field(default_factory=list)
    parallel: ParallelSpecConfig = Field(default_factory=ParallelSpecConfig)
    policy: ConvertPolicy = Field(default_factory=ConvertPolicy)
    defaults: ConvertDefaults = Field(default_factory=ConvertDefaults)
    dry_run: bool = False


_SAVE_TYPE_MAP = {
    "ascend_v1": "ascendv1",
    "ascendv1": "ascendv1",
    "ascendv1_saver": "ascendv1",
    "huggingface": "huggingface",
    "hf": "huggingface",
    "compressed_tensors": "compressed_tensors",
}


def _preprocess_to_rules(spec: ModelslimConvertServiceConfig) -> list[WeightMappingRule]:
    rules: list[WeightMappingRule] = []
    for idx, raw in enumerate(spec.preprocess):
        ptype = raw.get("type")
        if ptype == "rename":
            cfg = RenamePreprocessConfig.model_validate(raw)
            for pat_idx, pat in enumerate(cfg.patterns):
                rules.append(
                    WeightMappingRule(
                        id=f"rename_{idx}_{pat_idx}",
                        source_patterns=[pat.from_],
                        target_patterns=[pat.to],
                        ops=[WeightOpConfig(type="rename")],
                    ),
                )
        elif ptype == "convert":
            cfg = ConvertPreprocessConfig.model_validate(raw)
            ops = _map_convert_ops(cfg.ops)
            rules.append(
                WeightMappingRule(
                    id=f"convert_{idx}",
                    source_patterns=list(cfg.source),
                    target_patterns=list(cfg.target),
                    ops=ops,
                    module_kind="linear",
                    reversible=True,
                ),
            )
        else:
            raise ValueError(f"Unsupported preprocess type: {ptype!r}")
    return rules


def _map_convert_ops(ops: list[ConvertOpConfig]) -> list[WeightOpConfig]:
    mapped: list[WeightOpConfig] = []
    for op in ops:
        if op.type == "chunk":
            mapped.append(
                WeightOpConfig(
                    type="split_fused_gate_up",
                    params={
                        "split_dim": op.dim if op.dim is not None else 1,
                        "projections": op.projections or ["gate_proj", "up_proj"],
                    },
                ),
            )
        elif op.type == "merge":
            mapped.append(
                WeightOpConfig(
                    type="merge_gate_up",
                    params={"split_dim": op.dim if op.dim is not None else 0},
                ),
            )
        else:
            mapped.append(WeightOpConfig(type=op.type, params=op.model_dump(exclude={"type"})))
    return mapped


# 源 IR -> (source_format, 额外 tensor 绑定)。决定虚拟树如何绑定权重并供 router 选路。
_SOURCE_IR_BINDINGS: dict[IRKind, tuple[str, dict[str, str]]] = {
    IRKind.FP8_BLOCK: (
        "fp8_block",
        {"weight": "{module}.weight", "weight_scale_inv": "{module}.weight_scale_inv"},
    ),
    IRKind.FLOAT: ("bf16", {"weight": "{module}.weight"}),
}


def _infer_source_ir(route: list[IRKind] | str) -> IRKind:
    """显式 route 的首元素即源 IR；route=auto 时默认按 FLOAT(bf16) 处理。"""
    if isinstance(route, list) and route:
        return route[0]
    return IRKind.FLOAT


def _linears_to_module_and_convert_rules(
    linears: list[LinearConvertConfig],
) -> tuple[list[ModuleRule], list[ConvertRule]]:
    module_rules: list[ModuleRule] = []
    convert_rules: list[ConvertRule] = []
    for linear in linears:
        source_ir = _infer_source_ir(linear.route)
        source_format, tensor_map = _SOURCE_IR_BINDINGS.get(
            source_ir, _SOURCE_IR_BINDINGS[IRKind.FLOAT]
        )
        for pattern in linear.match:
            module_rules.append(
                ModuleRule(
                    match=pattern,
                    module_kind="linear",
                    source_format=source_format,
                    source_ir=source_ir,
                    tensor_map=dict(tensor_map),
                ),
            )
            convert_rules.append(
                ConvertRule(
                    match=pattern,
                    target_ir=linear.target,
                    route=linear.route,
                ),
            )
    return module_rules, convert_rules


def _resolve_dst_format(save: list[SaveConfig], defaults: ConvertDefaults) -> str:
    if save:
        return _SAVE_TYPE_MAP.get(save[0].type.lower(), save[0].type.lower())
    return defaults.dst_format


def spec_to_convert_config(
    spec: ModelslimConvertServiceConfig | dict[str, Any],
    model_path: str,
    save_path: str,
    model_family: str | None = None,
) -> ConvertConfig:
    """将 quant spec 转为可执行的 ``ConvertConfig``。"""
    if not isinstance(spec, ModelslimConvertServiceConfig):
        spec = ModelslimConvertServiceConfig.model_validate(spec)

    module_rules, convert_rules = _linears_to_module_and_convert_rules(spec.linears)
    parallel = ParallelConfig(
        max_workers=spec.parallel.workers,
        max_inflight_bytes=spec.parallel.max_inflight_bytes,
        prefetch_tasks=spec.parallel.prefetch_tasks,
        task_granularity=spec.parallel.task_granularity,
        worker_backend=spec.parallel.backend,
        intra_group_workers=spec.parallel.intra_group_workers,
        max_group_size=spec.parallel.max_group_size,
        shard_cache_size=spec.parallel.shard_cache_size,
        worker_device=spec.parallel.worker_device,
        npu_max_workers=spec.parallel.npu_max_workers,
    )

    return ConvertConfig(
        model_path=model_path,
        save_path=save_path,
        model_family=model_family,
        dst_format=_resolve_dst_format(spec.save, spec.defaults),
        defaults=spec.defaults,
        preprocess_rules=_preprocess_to_rules(spec),
        module_rules=module_rules,
        convert_rules=convert_rules,
        policy=spec.policy,
        parallel=parallel,
        dry_run=spec.dry_run,
    )


def load_specific_config(yaml_spec: object) -> ModelslimConvertServiceConfig:
    """从 YAML spec 加载 modelslim_convert 配置。"""
    if isinstance(yaml_spec, ModelslimConvertServiceConfig):
        return yaml_spec
    if not isinstance(yaml_spec, dict):
        raise ValueError("task spec must be dict")
    return ModelslimConvertServiceConfig.model_validate(yaml_spec)
