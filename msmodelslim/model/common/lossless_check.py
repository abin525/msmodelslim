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
"""

from types import MappingProxyType
from typing import Mapping

import torch
from torch import nn


LOSSLESS_CHECK_OUTPUT_HEAD_REQUEST = "_lossless_check.output_head"
LOSSLESS_CHECK_MTP_REQUEST = "_lossless_check.mtp"


class LosslessCheckOutputHead(nn.Module):
    """Adapter-owned boundary that exposes the real final norm and output head."""

    def __init__(
        self,
        norm: nn.Module,
        head: nn.Module,
        *,
        norm_name: str,
        head_name: str,
        move_head_to_input_device: bool = False,
    ):
        super().__init__()
        # Keep the real modules owned by the model. Registering them again under this
        # ephemeral boundary would change module traversal and state-dict semantics.
        object.__setattr__(self, "_lossless_norm", norm)
        object.__setattr__(self, "_lossless_head", head)
        object.__setattr__(
            self,
            "_lossless_check_modules",
            MappingProxyType({norm_name: norm, head_name: head}),
        )
        self.move_head_to_input_device = move_head_to_input_device
        self.lossless_check_output_space = "model"

    @property
    def lossless_check_modules(self) -> Mapping[str, nn.Module]:
        return self._lossless_check_modules

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self._lossless_norm(hidden_states)
        if not self.move_head_to_input_device:
            return self._lossless_head(hidden_states)
        return _forward_on_input_device(self._lossless_head, hidden_states)


class LosslessCheckCallableBoundary(nn.Module):
    """Adapter-defined request boundary with an explicit structure map."""

    def __init__(self, modules: Mapping[str, nn.Module], forward, *, output_space: str):
        super().__init__()
        object.__setattr__(self, "_lossless_forward", forward)
        object.__setattr__(self, "_lossless_check_modules", MappingProxyType(dict(modules)))
        self.lossless_check_output_space = output_space

    @property
    def lossless_check_modules(self) -> Mapping[str, nn.Module]:
        return self._lossless_check_modules

    def forward(self, *args, **kwargs):
        return self._lossless_forward(*args, **kwargs)


class LosslessCheckAdapterMixin:
    """Internal adapter capability used only while a lossless-check run is active."""

    def enable_lossless_check_requests(self, enabled: bool) -> None:
        self._lossless_check_requests_enabled = bool(enabled)

    def is_lossless_check_requests_enabled(self) -> bool:
        return bool(getattr(self, "_lossless_check_requests_enabled", False))

    def get_lossless_check_output_head(
        self,
        model: nn.Module,
        *,
        norm_name: str = "model.norm",
        head_name: str = "lm_head",
        move_head_to_input_device: bool = False,
    ) -> LosslessCheckOutputHead:
        key = (id(model), norm_name, head_name, move_head_to_input_device)
        cached_key = getattr(self, "_lossless_check_output_head_key", None)
        if cached_key != key:
            self._lossless_check_output_head = LosslessCheckOutputHead(
                model.get_submodule(norm_name),
                model.get_submodule(head_name),
                norm_name=norm_name,
                head_name=head_name,
                move_head_to_input_device=move_head_to_input_device,
            )
            self._lossless_check_output_head_key = key
        return self._lossless_check_output_head


def _forward_on_input_device(module: nn.Module, value: torch.Tensor) -> torch.Tensor:
    parameters = tuple(module.parameters())
    if not parameters or parameters[0].device == value.device:
        return module(value)

    original_device = parameters[0].device
    module.to(value.device)
    try:
        return module(value)
    finally:
        module.to(original_device)
