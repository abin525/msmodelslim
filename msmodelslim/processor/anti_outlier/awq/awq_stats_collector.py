#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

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

from typing import Any, Callable, Dict, List, Optional
import inspect

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from .intermediate_cache import IntermediateCache
from ..common import HookManager
from msmodelslim.processor.anti_outlier.common.smooth_components import StatKey


class AWQStatsCollector:
    """Collects activation statistics (means and block kwargs) for AWQ."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.act_stats: Dict[str, Dict[str, Any]] = {}
        self.hook_manager = HookManager(model=model)
        self._kwargs_installed_module_names: set[str] = set()
    
    def observe_activation(self, module_name: str) -> None:
        hook_fn = self._make_mean_hook(module_name)
        self.hook_manager.install_hook(module_name, hook_fn)
    
    def observe_kwargs(self, module_name: str) -> None:
        if module_name in self._kwargs_installed_module_names:
            return
        hook_fn = self._make_kwargs_hook(module_name)
        self.hook_manager.install_pre_hook(module_name, hook_fn, with_kwargs=True)
        self._kwargs_installed_module_names.add(module_name)
    
    def get_activation_mean(self, module_name: str) -> Optional[torch.Tensor]:
        stat = self.act_stats.get(module_name)
        mean_tuple = stat.get(StatKey.STAT_KEY_MEAN) if stat else None
        return mean_tuple[0] if mean_tuple else None
    
    def get_block_kwargs(self, module_name: str) -> Optional[IntermediateCache]:
        stats = self.act_stats.get(module_name)
        return stats.get(StatKey.STAT_KEY_ARGS_AND_KWARGS) if stats else None

    def stop_observing(self) -> None:
        self.hook_manager.remove_all_hooks()
    
    def clear_stats(self) -> None:
        self.act_stats.clear()
    
    def _make_mean_hook(self, module_name: str) -> Callable:
        def activation_mean_hook(
            module: nn.Module,
            args: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ):
            activations = args[0].abs().detach()
            flat = activations.flatten(0, -2)
            current_count = flat.shape[0]
            current_mean = flat.mean(dim=0)
            
            if module_name not in self.act_stats:
                self.act_stats[module_name] = {}
    
            if StatKey.STAT_KEY_MEAN not in self.act_stats[module_name]:
                self.act_stats[module_name][StatKey.STAT_KEY_MEAN] = (current_mean.cpu(), current_count)
            else:
                old_mean, old_count = self.act_stats[module_name][StatKey.STAT_KEY_MEAN]
                old_mean = old_mean.to(current_mean.device)
                new_count = old_count + current_count
                new_mean = (old_mean * old_count + current_mean * current_count) / new_count
                self.act_stats[module_name][StatKey.STAT_KEY_MEAN] = (new_mean.cpu(), new_count)

        return activation_mean_hook

    def _make_kwargs_hook(self, module_name: str) -> Callable:
        def parent_kwargs_hook(
            module: nn.Module,
            args: tuple[torch.Tensor, ...],
            kwargs):
            values = inspect.signature(module.forward).bind(*args, **kwargs)
            if module_name not in self.act_stats:
                self.act_stats[module_name] = {}
            if StatKey.STAT_KEY_ARGS_AND_KWARGS not in self.act_stats[module_name]:
                self.act_stats[module_name][StatKey.STAT_KEY_ARGS_AND_KWARGS] = IntermediateCache(offload_device=torch.device("cpu"))
            self.act_stats[module_name][StatKey.STAT_KEY_ARGS_AND_KWARGS].append(values.arguments)
        return parent_kwargs_hook