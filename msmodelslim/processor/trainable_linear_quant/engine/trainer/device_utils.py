#!/usr/bin/env python
# -*- coding: UTF-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Device helpers for TLQ block training."""

from __future__ import annotations

from typing import Any, Union

import torch


def resolve_device_type(device: Union[str, torch.device]) -> str:
    """Return autocast-compatible device type string (e.g. ``cpu``, ``cuda``, ``npu``)."""
    return torch.device(device).type


def to_device(inputs: Any, device: Union[str, torch.device] = torch.device("cpu")) -> Any:
    """Recursively move tensors in nested inputs to ``device``."""
    if inputs is None:
        return None
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if isinstance(inputs, torch.Tensor):
        if inputs.device.type == dev.type and inputs.device.index == dev.index:
            return inputs
        return inputs.to(dev)
    if isinstance(inputs, dict):
        return {k: to_device(v, device) for k, v in inputs.items()}
    if isinstance(inputs, (list, tuple)):
        if len(inputs) > 0:
            return type(inputs)(to_device(inp, device) for inp in inputs)
    return inputs


__all__ = ["resolve_device_type", "to_device"]
