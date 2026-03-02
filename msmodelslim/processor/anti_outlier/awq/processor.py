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

from typing import Annotated, List, Optional, Any, Literal

from pydantic import AfterValidator, Field
from torch import nn
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.processor.anti_outlier.smooth_base import BaseSmoothProcessor
from msmodelslim.core.graph.adapter_types import MappingConfig
from msmodelslim.utils.validation.pydantic import is_string_list
from .awq_stats_collector import AWQStatsCollector
from .interface import AWQInterface
from .api import awq
from .common import AWQConfig, AWQContext
from .alpha_search import AWQAlphaSearcher

class AWQProcessorConfig(AutoProcessorConfig):
    type: Literal["awq"] = "awq"
    qconfig: LinearQConfig
    enable_subgraph_type: Annotated[list, AfterValidator(is_string_list)] = Field(
        default_factory=lambda: ["norm-linear", "linear-linear", "ov", "up-down"]
    )
    n_grid: Annotated[int, Field(gt=0)] = 20
    include: Optional[List[str]] = None
    exclude: Optional[List[str]] = None

    
@QABCRegistry.register(dispatch_key=AWQProcessorConfig, abc_class=AutoSessionProcessor)
class AWQProcessor(BaseSmoothProcessor):
    """
    AWQ (Activation-aware Weight Quantization) Processor
    """
    def __init__(self, model: nn.Module, config: AWQProcessorConfig, adapter: Any):
        super().__init__(model, config, adapter)
        self.adapter: AWQInterface = adapter
        self.stats_collector = AWQStatsCollector(model)
        self.awq_config = AWQConfig(
            version=1,
            awq_searcher=AWQAlphaSearcher(
                weight_qconfig=config.qconfig.weight,
                n_grid=config.n_grid,
            ),
        )
        self._module_to_name: dict[nn.Module, str] = {}
    
    def _validate_adapter_interface(self, adapter: Any) -> None:
        if not isinstance(adapter, AWQInterface):
            raise UnsupportedError(
                f"{adapter.__class__.__name__} does not implement AWQInterface",
                action=f"Please ensure {adapter.__class__.__name__} inherits from AWQInterface "
                f"and implements get_adapter_config_for_subgraph()",
            )
    
    def support_distributed(self) -> bool:
        return True
    
    def pre_run(self) -> None:
        self.global_adapter_config = self.adapter.get_adapter_config_for_subgraph()
        self._validate_parameters()
        self._module_to_name: dict[nn.Module, str] = {
            module: name for name, module in self.model.named_modules()
        }
    
    def preprocess(self, request: BatchProcessRequest) -> None:
        self.adapter_config = self._filter_adapter_configs_by_config(
            self.global_adapter_config,
            self.config,
            request.name
        )
        get_logger().debug(
            "Processed %d subgraphs for submodule %s",
            len(self.adapter_config), request.name
        )

        for adapter_config in self.adapter_config:
            self._install_hooks(adapter_config.mapping)

    def _install_hooks(self, mapping_config: MappingConfig) -> None:
        """Install activation-mean and kwargs hooks for a single subgraph."""
        target = mapping_config.targets[0] if mapping_config.targets else None
        if target is not None:
            self.stats_collector.observe_activation(target)
        inspect_module = mapping_config.module2inspect
        if inspect_module is not None:
            self.stats_collector.observe_kwargs(inspect_module)

    def postprocess(self, request: BatchProcessRequest) -> None:
        self.stats_collector.stop_observing()

        self._process_subgraphs_by_priority()
        
        self.stats_collector.clear_stats()
        self.adapter_config = None

    def apply_smooth_algorithm(self, subgraph_obj: Any, linear_names: List[str]) -> None:
        target_name = linear_names[0] if linear_names else None
        if target_name is None:
            get_logger().warning("No target names for subgraph, skipping")
            return

        inspect_module = getattr(subgraph_obj, "module2inspect", None)
        if inspect_module is None:
            get_logger().warning("No inspect module for subgraph with target %s, skipping", linear_names)
            return
        inspect_module_name = self._module_to_name.get(inspect_module)
        if inspect_module_name is None:
            get_logger().warning("No name found for inspect module of subgraph with target %s, skipping", linear_names)
            return
    
        context = self._build_awq_context(target_name, inspect_module_name)
        if context is None:
            get_logger().warning("No statistics for subgraph with target %s, skipping", linear_names)
            return
        awq(subgraph_obj, self.awq_config, context)
        
    def _build_awq_context(
        self, target_name: str, inspect_module_name: str,
    ) -> Optional[AWQContext]:
        act_mean = self.stats_collector.get_activation_mean(target_name)
        if act_mean is None:
            get_logger().warning(
                "No activation mean for target module %s, skipping", target_name
            )
            return None
        
        block_kwargs = self.stats_collector.get_block_kwargs(inspect_module_name)
        if block_kwargs is None or len(block_kwargs) == 0:
            get_logger().warning(
                "No kwargs cache for parent module %s, skipping", inspect_module_name
            )
            return None
        
        return AWQContext(
            act_mean=act_mean,
            block_kwargs=block_kwargs,
        )