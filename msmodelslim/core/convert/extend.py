#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

Convert 扩展注册表：量化模式识别、源 IR 绑定、auto route 的统一接入点。

新增量化模式或转换路径时，优先通过本模块的 ``register_*`` API 注册，而无需修改
``source_ir`` / ``auto_routes`` / ``config_mapper`` 等编排代码。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from msmodelslim.core.convert.quant_mode import (
    CheckpointProfile,
    QuantMode,
    all_physical_suffixes,
    tensor_map_from_aliases,
)
from msmodelslim.core.convert.types import IRKind, TensorRef
from msmodelslim.utils.exception import UnsupportedError

if TYPE_CHECKING:
    from msmodelslim.core.convert.protocol import IIRTransformProcessor
    from msmodelslim.core.convert.router import IRRouter


@dataclass(frozen=True)
class SourceIRBinding:
    """源 IR 对应的 ``source_format`` 与默认 ``tensor_map`` 模板。"""

    source_format: str
    tensor_map: dict[str, str]


class CheckpointFormatDetector(ABC):
    """从 ``config.json`` 识别 checkpoint 级量化 layout（内部兼容，扩展请用 ``QuantMode``）。"""

    @property
    @abstractmethod
    def quant_method(self) -> str | None:
        """``quantization_config.quant_method``；浮点 checkpoint 为 ``None``。"""

    @property
    @abstractmethod
    def layout(self) -> str:
        """layout 名称，与 HuggingFace checkpoint 量化 layout 约定一致。"""

    @abstractmethod
    def detect(self, cfg: dict, qcfg: dict | None) -> CheckpointProfile:
        """识别 checkpoint profile；不匹配时应 raise ``ValueError``。"""

    @abstractmethod
    def infer_module_ir(self, profile: CheckpointProfile, bindings: dict[str, TensorRef]) -> IRKind | None:
        """结合 profile 与模块 tensor_bindings 推断模块源 IR。"""


class ModuleTensorProbe(ABC):
    """模块级 tensor 探针（遗留接口，新扩展请用 ``QuantMode.decide_module_ir``）。"""

    name: str

    @property
    def priority(self) -> int:
        return 0

    @abstractmethod
    def probe(self, bindings: dict[str, TensorRef]) -> IRKind | None: ...


class _QuantModeDetectorAdapter(CheckpointFormatDetector):
    """将 ``QuantMode`` 适配为 ``CheckpointFormatDetector``（内部使用）。"""

    def __init__(self, mode: QuantMode) -> None:
        self._mode = mode

    @property
    def quant_method(self) -> str | None:
        return self._mode.quant_method

    @property
    def layout(self) -> str:
        return self._mode.layout

    def detect(self, cfg: dict, qcfg: dict | None) -> CheckpointProfile:
        self._mode.validate_config(cfg, qcfg)
        return self._mode.build_profile(cfg, qcfg)

    def infer_module_ir(self, profile: CheckpointProfile, bindings: dict[str, TensorRef]) -> IRKind | None:
        kind = self._mode.decide_module_ir(profile, bindings)
        if kind == IRKind.UNKNOWN:
            return None
        return kind


class ConvertExtensionRegistry:
    """Convert 扩展项的进程内注册表。"""

    def __init__(self) -> None:
        self._quant_modes: dict[str | None, QuantMode] = {}
        self._layout_modes: dict[str, QuantMode] = {}
        self._checkpoint_detectors: dict[str | None, CheckpointFormatDetector] = {}
        self._layout_detectors: dict[str, CheckpointFormatDetector] = {}
        self._module_probes: list[ModuleTensorProbe] = []
        self._source_bindings: dict[IRKind, SourceIRBinding] = {}
        self._auto_routes: dict[tuple[IRKind, IRKind], list[IRKind]] = {}
        self._suffix_to_mode: dict[str, tuple[str, str]] = {}
        self._module_path_suffixes: tuple[str, ...] = ()
        self._builtin_loaded = False

    def register_quant_mode(self, mode: QuantMode, *, source_format: str | None = None) -> None:
        key = mode.quant_method
        if key in self._quant_modes:
            existing = self._quant_modes[key]
            raise ValueError(
                f"quant_mode already registered for quant_method={key!r}: {existing.name!r}",
            )
        self._quant_modes[key] = mode
        self._layout_modes[mode.layout] = mode
        adapter = _QuantModeDetectorAdapter(mode)
        self._checkpoint_detectors[key] = adapter
        self._layout_detectors[mode.layout] = adapter

        if mode.source_ir not in self._source_bindings:
            fmt = source_format or mode.source_format
            self._source_bindings[mode.source_ir] = SourceIRBinding(
                source_format=fmt,
                tensor_map=tensor_map_from_aliases(mode),
            )

        self._rebuild_suffix_index()

    def register_checkpoint_detector(self, detector: CheckpointFormatDetector) -> None:
        self._checkpoint_detectors[detector.quant_method] = detector
        self._layout_detectors[detector.layout] = detector

    def register_module_probe(self, probe: ModuleTensorProbe) -> None:
        self._module_probes.append(probe)
        self._module_probes.sort(key=lambda p: p.priority, reverse=True)

    def register_source_ir_binding(self, ir_kind: IRKind, binding: SourceIRBinding) -> None:
        self._source_bindings[ir_kind] = binding

    def register_auto_route(self, src_ir: IRKind, dst_ir: IRKind, route: list[IRKind]) -> None:
        self._auto_routes[(src_ir, dst_ir)] = list(route)

    def get_quant_mode(self, quant_method: str | None) -> QuantMode | None:
        self._ensure_builtin()
        return self._quant_modes.get(quant_method)

    def get_mode_for_layout(self, layout: str) -> QuantMode | None:
        self._ensure_builtin()
        return self._layout_modes.get(layout)

    def get_mode_for_source_ir(self, ir_kind: IRKind) -> QuantMode | None:
        self._ensure_builtin()
        for mode in self._quant_modes.values():
            if mode.source_ir == ir_kind:
                return mode
        return None

    def resolve_quant_mode(self, cfg: dict) -> QuantMode:
        self._ensure_builtin()
        qcfg = cfg.get("quantization_config")
        if _is_empty_qcfg(qcfg):
            mode = self._quant_modes.get(None)
            if mode is None:
                raise ValueError("no quant_mode registered for float layout")
            return mode

        if not isinstance(qcfg, dict):
            raise ValueError("quantization_config must be a dict")

        method = qcfg.get("quant_method")
        if method is None:
            raise ValueError("quantization_config missing quant_method")

        supported = self.supported_quant_methods()
        if method not in supported:
            raise ValueError(
                f"unsupported quant_method: {method!r}; only {sorted(supported)} are supported for convert",
            )

        mode = self._quant_modes.get(method)
        if mode is None:
            raise ValueError(f"no quant_mode registered for quant_method={method!r}")
        mode.validate_config(cfg, qcfg)
        return mode

    def get_source_ir_binding(self, ir_kind: IRKind) -> SourceIRBinding | None:
        self._ensure_builtin()
        return self._source_bindings.get(ir_kind)

    def merged_auto_tensor_map(self) -> dict[str, str]:
        """合并所有已注册源 IR 的 tensor_map，供 ``route: auto`` 虚拟树绑定。"""
        self._ensure_builtin()
        merged: dict[str, str] = {}
        for binding in self._source_bindings.values():
            merged.update(binding.tensor_map)
        return merged

    def module_path_suffixes(self) -> tuple[str, ...]:
        """反推 module_path 时使用的物理后缀集合（带点，长度降序）。"""
        self._ensure_builtin()
        return self._module_path_suffixes

    def supported_quant_methods(self) -> frozenset[str]:
        self._ensure_builtin()
        return frozenset(k for k in self._quant_modes if k is not None)

    def detect_checkpoint_profile(self, cfg: dict) -> CheckpointProfile:
        mode = self.resolve_quant_mode(cfg)
        qcfg = cfg.get("quantization_config")
        if _is_empty_qcfg(qcfg):
            return mode.build_profile(cfg, None)
        return mode.build_profile(cfg, qcfg)

    def decide_module_ir(self, profile: CheckpointProfile, bindings: dict[str, TensorRef]) -> IRKind:
        self._ensure_builtin()
        mode = self._layout_modes.get(profile.layout)
        if mode is None:
            return IRKind.UNKNOWN
        return mode.decide_module_ir(profile, bindings)

    def probe_module_bindings(self, bindings: dict[str, TensorRef]) -> IRKind | None:
        self._ensure_builtin()
        for probe in self._module_probes:
            kind = probe.probe(bindings)
            if kind is not None:
                return kind
        return None

    def infer_module_ir_from_bindings(self, bindings: dict[str, TensorRef]) -> IRKind | None:
        """无 checkpoint 量化配置时，仅凭模块 tensor_bindings 推断源 IR。"""
        self._ensure_builtin()
        probed = self.probe_module_bindings(bindings)
        if probed is not None:
            return probed
        stub = CheckpointProfile(layout="float")
        for mode in self._layout_modes.values():
            if mode.layout == "float":
                continue
            kind = mode.decide_module_ir(stub, bindings)
            if kind not in (IRKind.UNKNOWN, IRKind.FLOAT):
                return kind
        return None

    def infer_module_ir_from_profile(
        self,
        profile: CheckpointProfile,
        bindings: dict[str, TensorRef],
    ) -> IRKind | None:
        kind = self.decide_module_ir(profile, bindings)
        if kind == IRKind.UNKNOWN:
            return None
        return kind

    def resolve_auto_route(self, src_ir: IRKind, dst_ir: IRKind) -> list[IRKind]:
        self._ensure_builtin()
        if src_ir == dst_ir:
            return [src_ir]
        route = self._auto_routes.get((src_ir, dst_ir))
        if route is None:
            raise UnsupportedError(
                f"No auto route from {src_ir.value} to {dst_ir.value}. "
                "Specify an explicit route in convert_rules or call register_auto_route.",
            )
        return list(route)

    def _validate_aliases_for_mode(self, mode: QuantMode) -> None:
        for alias in _discriminative_aliases(mode):
            owner = self._suffix_to_mode.get(alias)
            if owner is not None and owner[0] != mode.name:
                raise ValueError(
                    f"tensor alias conflict: suffix {alias!r} registered by {owner[0]!r} "
                    f"and {mode.name!r} (logical={owner[1]!r})",
                )
            self._suffix_to_mode[alias] = (mode.name, _logical_for_alias(mode, alias))

    def _rebuild_suffix_index(self) -> None:
        self._suffix_to_mode.clear()
        for mode in self._quant_modes.values():
            self._validate_aliases_for_mode(mode)
        self._module_path_suffixes = all_physical_suffixes(tuple(self._quant_modes.values()))

    def _ensure_builtin(self) -> None:
        if self._builtin_loaded:
            return
        from msmodelslim.core.quant_service.modelslim_convert.detection.builtin import register_builtin_extensions

        register_builtin_extensions(self)
        self._builtin_loaded = True


_REGISTRY = ConvertExtensionRegistry()


def get_convert_extension_registry() -> ConvertExtensionRegistry:
    return _REGISTRY


def register_quant_mode(mode: QuantMode, *, source_format: str | None = None) -> None:
    _REGISTRY.register_quant_mode(mode, source_format=source_format)


def register_checkpoint_detector(detector: CheckpointFormatDetector) -> None:
    _REGISTRY.register_checkpoint_detector(detector)


def register_module_probe(probe: ModuleTensorProbe) -> None:
    _REGISTRY.register_module_probe(probe)


def register_source_ir_binding(ir_kind: IRKind, binding: SourceIRBinding) -> None:
    _REGISTRY.register_source_ir_binding(ir_kind, binding)


def register_auto_route(src_ir: IRKind, dst_ir: IRKind, route: list[IRKind]) -> None:
    _REGISTRY.register_auto_route(src_ir, dst_ir, route)


def register_convert_capability(
    *,
    quant_mode: QuantMode | None = None,
    source_ir_binding: tuple[IRKind, SourceIRBinding] | None = None,
    processors: list[IIRTransformProcessor] | None = None,
    auto_routes: list[tuple[IRKind, IRKind, list[IRKind]]] | None = None,
    router: IRRouter | None = None,
) -> None:
    """
    聚合注册入口：依次注册 QuantMode / SourceIRBinding / processor / auto_route 并校验。
    """
    if quant_mode is not None:
        fmt = source_ir_binding[1].source_format if source_ir_binding else None
        register_quant_mode(quant_mode, source_format=fmt)

    if source_ir_binding is not None:
        ir_kind, binding = source_ir_binding
        register_source_ir_binding(ir_kind, binding)
    elif quant_mode is not None:
        binding = _REGISTRY.get_source_ir_binding(quant_mode.source_ir)
        if binding is None:
            raise ValueError(
                f"source_ir_binding missing for {quant_mode.source_ir.value}; "
                "pass source_ir_binding or ensure tensor_aliases is non-empty",
            )

    if processors:
        from msmodelslim.processor.convert.registry import register_convert_processor

        r = router
        for proc in processors:
            r = register_convert_processor(proc, router=r)

    if auto_routes:
        from msmodelslim.core.convert.router import IRRouter

        r = router or IRRouter.default()
        for _src, _dst, route in auto_routes:
            register_auto_route(_src, _dst, route)
            r.validate_route(route)


def get_source_ir_binding(ir_kind: IRKind) -> SourceIRBinding:
    binding = _REGISTRY.get_source_ir_binding(ir_kind)
    if binding is None:
        raise KeyError(f"no SourceIRBinding registered for {ir_kind.value}")
    return binding


def merged_auto_tensor_map() -> dict[str, str]:
    return _REGISTRY.merged_auto_tensor_map()


def module_path_suffixes() -> tuple[str, ...]:
    return _REGISTRY.module_path_suffixes()


def detect_checkpoint_profile(cfg: dict) -> CheckpointProfile:
    return _REGISTRY.detect_checkpoint_profile(cfg)


def resolve_quant_mode(cfg: dict) -> QuantMode:
    return _REGISTRY.resolve_quant_mode(cfg)


def resolve_auto_route(src_ir: IRKind, dst_ir: IRKind) -> list[IRKind]:
    return _REGISTRY.resolve_auto_route(src_ir, dst_ir)


def source_format_for_ir(kind: IRKind) -> str | None:
    binding = _REGISTRY.get_source_ir_binding(kind)
    return binding.source_format if binding else None


def is_empty_qcfg(qcfg: object) -> bool:
    return _is_empty_qcfg(qcfg)


def _is_empty_qcfg(qcfg: object) -> bool:
    return qcfg is None or qcfg == {} or qcfg == []


def _discriminative_aliases(mode: QuantMode) -> frozenset[str]:
    """参与跨模式冲突检测的后缀（量化层判别用别名）。"""
    out: set[str] = set()
    for logical in mode.quant_marker_logicals:
        out.update(mode.tensor_aliases.get(logical, ()))
    return frozenset(out)


def _logical_for_alias(mode: QuantMode, alias: str) -> str:
    for logical, aliases in mode.tensor_aliases.items():
        if alias in aliases:
            return logical
    return alias
