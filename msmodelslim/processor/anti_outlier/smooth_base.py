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

from abc import ABC, abstractmethod
from typing import List, Optional, Any

from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.graph.adapter_filter import filter_adapter_configs_for_processor
from msmodelslim.core.graph.adapter_types import AdapterConfig
from msmodelslim.core.graph.subgraph_builder import (
    build_subgraph_from_adapter,
    maybe_finalize_ov_virtual_v,
)
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.processor.anti_outlier.default.model_adapter import get_adapter_config_for_subgraph as default_get_adapter_config
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger
from .common import (
    HookManager,
    SubgraphRegistry
)


class BaseSmoothProcessor(AutoSessionProcessor, ABC):
    """
    Base Smooth Processor

    Responsibilities:
    1. Provide processing flow framework (template method)
    2. Define abstract interfaces (implemented by subclasses)
    3. Manage common resources (config, hooks, context)
    """
    SUBGRAPH_PRIORITY = {
        "up-down": 1,
        "ov": 2,
        "norm-linear": 4,
        "linear-linear": 3
    }

    def __init__(self, model: nn.Module, config: AutoProcessorConfig, adapter: Optional[Any] = None):
        super().__init__(model)
        self.model = model
        self.is_defalut_adapter = False
        self._validate_adapter_interface(adapter)
        self.adapter = adapter
        self.config = config
        self.hook_manager = HookManager(model)
        self.context_builder = None
        self.global_adapter_config = None
        self.adapter_config = None
        self.stats_collector = None
    @abstractmethod
    def apply_smooth_algorithm(self, subgraph_obj: Any, linear_names: List[str]) -> None:
        """Apply smooth algorithm (must be implemented by subclass)"""
        ...

    @abstractmethod
    def _validate_adapter_interface(self, adapter: object) -> None:
        """Validate if the adapter implements the required interface.
           Raise UnsupportedError if the adapter does not implement the required interface.
        """
        ...

    def preprocess(self, request: BatchProcessRequest) -> None:
        if self.is_defalut_adapter:
            self.global_adapter_config = default_get_adapter_config(request)
        elif self.global_adapter_config is None:
            self.global_adapter_config = self.adapter.get_adapter_config_for_subgraph()
        self._validate_parameters()
        self.adapter_config = self._filter_adapter_configs_by_config(
            self.global_adapter_config,
            self.config,
            request.name,
        )
        get_logger().debug(
            "Processed %d subgraphs for submodule %s",
            len(self.adapter_config), request.name
        )
        self._install_statistics_hooks()

    def postprocess(self, request: BatchProcessRequest) -> None:
        self._process_subgraphs_by_priority()

        # Cleanup resources
        if self.stats_collector:
            self.stats_collector.clear_stats()
        self._remove_all_hooks()
        get_logger().debug("Completed smoothing, cleared statistics and hooks")

    def _validate_parameters(self) -> None:
        """Validate all parameter legality"""
        valid_types = SubgraphRegistry.get_all_supported_types()
        for subgraph_type in self.config.enable_subgraph_type:
            if not SubgraphRegistry.is_supported(subgraph_type):
                raise SchemaValidateError(
                    f"Elements in enable_subgraph_type must be in {valid_types}, "
                    f"current element: {subgraph_type}",
                    action=f"Please use only valid subgraph types: {valid_types}")

    def _filter_adapter_configs_by_config(
        self,
        adapter_configs: List[AdapterConfig],
        config: AutoProcessorConfig,
        scope: str,
    ) -> List[AdapterConfig]:
        return filter_adapter_configs_for_processor(
            adapter_configs, config, scope
        )

    def _install_statistics_hooks(self) -> None:
        """Install statistics hooks for all subgraph targets"""
        for adapter_config in self.adapter_config:
            # 只收集targets中第一个层的激活
            target_name = adapter_config.mapping.targets[0]
            get_logger().debug("Installing statistics hooks for %s", target_name)
            hook_fn = self.stats_collector.create_hook(target_name, adapter_config.subgraph_type)
            self.hook_manager.install_hook(target_name, hook_fn, adapter_config.subgraph_type)

    def _process_subgraphs_by_priority(self) -> None:
        """Process subgraphs in priority order"""
        get_logger().debug("Starting smoothing application")
        sorted_configs = sorted(
            self.adapter_config,
            key=lambda x: self.SUBGRAPH_PRIORITY.get(x.subgraph_type, 999)
        )

        for idx, adapter_config in enumerate(sorted_configs, start=1):
            priority = self.SUBGRAPH_PRIORITY.get(adapter_config.subgraph_type, 999)
            module_name = adapter_config.mapping.source \
                if adapter_config.mapping.source else adapter_config.mapping.targets[0]
            get_logger().debug(
                "  %d. %s (priority: %d) - %s", idx, adapter_config.subgraph_type, priority, module_name
            )
            self._process_single_subgraph(adapter_config)

    def _process_single_subgraph(self, adapter_config: AdapterConfig) -> None:
        """Process single subgraph via ``core.graph.build_subgraph_from_adapter``."""
        built = build_subgraph_from_adapter(
            self.model, adapter_config, adapter=self.adapter
        )
        if built is None:
            return
        get_logger().debug(
            "    Mapping: %s -> %s",
            adapter_config.mapping.source,
            adapter_config.mapping.targets,
        )
        self.apply_smooth_algorithm(built.subgraph, built.linear_names)
        maybe_finalize_ov_virtual_v(built.subgraph)

    def _remove_all_hooks(self) -> None:
        """Remove all installed hooks"""
        self.hook_manager.remove_all_hooks()
