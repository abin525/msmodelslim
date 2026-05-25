#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""TLQ 数学内核：可监听伪量化流水线 + dtype 族注册。"""

from .base import FakeQuantStage, TLQKernel
from .context import (
    FakeQuantListener,
    FakeQuantOptions,
    FakeQuantPatch,
    FakeQuantPipelineContext,
    FakeQuantResult,
    QuantSide,
    make_float_storage,
)
from .registry import (
    create_tlq_kernel,
    ensure_tlq_kernel_registered,
    register_tlq_kernel,
    registered_tlq_dispatch_keys,
    tlq_kernel_dispatch_key,
)

__all__ = [
    "FakeQuantListener",
    "FakeQuantOptions",
    "FakeQuantPatch",
    "FakeQuantPipelineContext",
    "FakeQuantResult",
    "FakeQuantStage",
    "QuantSide",
    "TLQKernel",
    "create_tlq_kernel",
    "ensure_tlq_kernel_registered",
    "make_float_storage",
    "register_tlq_kernel",
    "registered_tlq_dispatch_keys",
    "tlq_kernel_dispatch_key",
]
