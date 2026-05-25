#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""TLQ Kernel 注册表：按 ``(q_dtype, storage_dtype, scope, symmetric)`` 分发。"""

from __future__ import annotations

from typing import Dict, Literal, Tuple, Type, TypeVar

from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.ir.qal import QDType, QScope
from msmodelslim.utils.exception import UnsupportedError

from .base import TLQKernel
from .context import QuantSide

__all__ = [
    "TLQKernelDispatchKey",
    "register_tlq_kernel",
    "create_tlq_kernel",
    "tlq_kernel_dispatch_key",
    "registered_tlq_dispatch_keys",
    "ensure_tlq_kernel_registered",
]

TLQKernelDispatchKey = Tuple[QDType, QDType, QScope, bool]

_KERNEL_REGISTRY: Dict[TLQKernelDispatchKey, Type[TLQKernel]] = {}

T = TypeVar("T", bound=Type[TLQKernel])


def _coerce_dispatch_key(key: Tuple) -> TLQKernelDispatchKey:
    if len(key) != 4:
        raise ValueError(
            f"TLQ kernel dispatch_key must be (q_dtype, storage_dtype, scope, symmetric), got {key!r}"
        )
    q_dtype, storage_dtype, scope, symmetric = key
    return (
        QDType(q_dtype),
        QDType(storage_dtype),
        QScope(scope),
        bool(symmetric),
    )


def tlq_kernel_dispatch_key(config: QConfig) -> TLQKernelDispatchKey:
    q_dtype = QDType(config.dtype)
    return (q_dtype, q_dtype, QScope(config.scope), bool(config.symmetric))


def register_tlq_kernel(*dispatch_keys: Tuple) -> callable[[T], T]:
    if not dispatch_keys:
        raise ValueError("register_tlq_kernel requires at least one dispatch_key")

    def decorator(cls: T) -> T:
        for raw_key in dispatch_keys:
            key = _coerce_dispatch_key(raw_key)
            if key in _KERNEL_REGISTRY and _KERNEL_REGISTRY[key] is not cls:
                raise ValueError(
                    f"TLQ kernel dispatch key {key!r} already registered to "
                    f"{_KERNEL_REGISTRY[key]!r}, cannot register {cls!r}"
                )
            _KERNEL_REGISTRY[key] = cls
        return cls

    return decorator


def registered_tlq_dispatch_keys() -> list[TLQKernelDispatchKey]:
    return list(_KERNEL_REGISTRY.keys())


def create_tlq_kernel(config: QConfig, side: QuantSide) -> TLQKernel:
    key = tlq_kernel_dispatch_key(config)
    if key not in _KERNEL_REGISTRY:
        raise UnsupportedError(
            f"No TLQ kernel for dispatch key {key!r}",
            action=f"Register a kernel for this scheme; registered: {registered_tlq_dispatch_keys()}",
        )
    return _KERNEL_REGISTRY[key](config, side)


def ensure_tlq_kernel_registered(config: QConfig, *, role: Literal["weight", "act"]) -> None:
    _ = role
    key = tlq_kernel_dispatch_key(config)
    if key not in _KERNEL_REGISTRY:
        raise UnsupportedError(
            f"No TLQ kernel for {role} config dispatch key {key!r}",
            action=f"Registered keys: {registered_tlq_dispatch_keys()}",
        )


def _ensure_builtin_kernels_registered() -> None:
    from . import int as _int  # noqa: F401


_ensure_builtin_kernels_registered()
