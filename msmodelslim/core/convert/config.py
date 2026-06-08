#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Pydantic configuration schemas for ``msmodelslim convert``.

Three rule families are kept separate on purpose:
  - ``preprocess_rules``: structural changes to the weight map
  - ``module_rules``: virtual tree construction and tensor bindings
  - ``convert_rules``: per-layer target IR and routing constraints
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from msmodelslim.core.convert.types import IRKind

# 产品约束：W8A8_MXFP8 权重仅在昇腾 NPU 上运行，落盘须走 AscendV1，不用 HF/compressed_tensors。
_MXFP8_TARGET_IR = IRKind.W8A8_MXFP8
_ASCENDV1_DST_FORMATS = frozenset({"ascendv1", "ascendv1_saver"})


class WeightOpConfig(BaseModel):
    """Declarative weight-map operation (chunk, concat, rename, ...)."""

    model_config = ConfigDict(extra="forbid")

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class WeightMappingRule(BaseModel):
    """
    Preprocess rule: map checkpoint keys to logical keys via structural ops.

    Inspired by HuggingFace ``WeightConverter`` / ``ConversionOps``; applied
  to the catalog before virtual tree construction.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    source_patterns: list[str]
    target_patterns: list[str]
    ops: list[WeightOpConfig] = Field(default_factory=list)
    module_kind: str = "linear"
    reversible: bool = True


class ModuleRule(BaseModel):
    """
    Virtual-tree rule: which modules exist and how checkpoint keys bind to IR fields.
    """

    model_config = ConfigDict(extra="forbid")

    match: str
    module_kind: str = "linear"
    source_format: str | None = None
    source_ir: IRKind | None = None
    tensor_map: dict[str, str] = Field(default_factory=dict)
    convert: bool = True
    defaults: dict[str, Any] = Field(default_factory=dict)


class ConvertRule(BaseModel):
    """Per-layer conversion target and optional explicit route."""

    model_config = ConfigDict(extra="forbid")

    match: str
    target_ir: IRKind
    route: list[IRKind] | Literal["auto"] = "auto"
    action: Literal["transform", "passthrough", "skip"] = "transform"


class ConvertDefaults(BaseModel):
    """Global defaults when rules omit fields."""

    model_config = ConfigDict(extra="forbid")

    src_format: str = "auto"
    dst_format: str = "ascendv1"
    dst_ir: IRKind | None = None


class ConvertPolicy(BaseModel):
    """Algorithm knobs that are not part of routing itself."""

    model_config = ConfigDict(extra="allow")

    detection_mode: Literal["strict", "permissive"] = "strict"
    copy_unparsed_tensors: bool = False
    # When set, ``copy_unparsed_tensors`` only attaches keys whose module path fnmatch these scopes.
    copy_unparsed_scope: list[str] = Field(default_factory=list)
    # After convert, write every catalog tensor not consumed by IR/tree (mtp.*, lm_head, …) as FLOAT.
    preserve_all_tensors: bool = True
    preserve_preprocessed_layout: bool = False
    mxfp8_group_size: int | None = None
    num_experts: int | None = None


class ParallelConfig(BaseModel):
    """Worker pool and memory budget for IR-task execution."""

    model_config = ConfigDict(extra="forbid")

    max_workers: int = 1
    max_inflight_bytes: int | None = None
    max_tensor_bytes_per_task: int | None = None
    shard_cache_size: int = 2
    worker_device: Literal["cpu", "npu", "auto"] = "cpu"
    prefetch_tasks: int = 2
    save_in_main_process: bool = True
    task_granularity: Literal["ir_task", "dependency_group"] = "dependency_group"
    return_mode: Literal["tensor_ref", "state_dict"] = "state_dict"


class ConvertConfig(BaseModel):
    """
    Top-level convert job configuration loaded from CLI/YAML.
    """

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    model_path: str
    save_path: str
    config_path: str | None = None
    model_family: str | None = None
    scope: str | None = None
    dst_format: str = "ascendv1"
    defaults: ConvertDefaults = Field(default_factory=ConvertDefaults)
    preprocess_rules: list[WeightMappingRule] = Field(default_factory=list)
    module_rules: list[ModuleRule] = Field(default_factory=list)
    convert_rules: list[ConvertRule] = Field(default_factory=list)
    policy: ConvertPolicy = Field(default_factory=ConvertPolicy)
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)
    dry_run: bool = False

    @field_validator("model_path", "save_path", mode="after")
    @classmethod
    def _non_empty_path(cls, v: str) -> str:
        if not v or not str(v).strip():
            raise ValueError("path must be non-empty")
        return v

    @model_validator(mode="after")
    def _mxfp8_requires_ascendv1(self) -> ConvertConfig:
        """任意 convert_rule 目标为 W8A8_MXFP8 时，dst_format 必须为 ascendv1。"""
        wants_mxfp8 = any(
            r.action == "transform" and r.target_ir == _MXFP8_TARGET_IR for r in self.convert_rules
        )
        if not wants_mxfp8:
            return self
        dst = self.dst_format.lower()
        if dst not in _ASCENDV1_DST_FORMATS:
            raise ValueError(
                f"target_ir W8A8_MXFP8 requires dst_format ascendv1 (Ascend NPU deployment); "
                f"got dst_format={self.dst_format!r}. Use huggingface/compressed_tensors only for "
                f"FLOAT targets (e.g. fp8_block -> bf16)."
            )
        return self
