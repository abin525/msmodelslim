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

from typing import List
import torch.nn as nn
from msmodelslim.core.graph.adapter_types import AdapterConfig, MappingConfig
from msmodelslim.utils.logging import get_logger
from .model_structure_retriever import collect_shared_input_modules
from .dummy_input_forward import llm_dummy_forward
from .model_structure_retriever import is_layernorm

def get_adapter_config_for_subgraph(fallback) -> List[AdapterConfig]:
        """通过 set_model() 注入的模型做一次 hook 检测，返回子图 AdapterConfig 列表。"""
        model = fallback._model
        if model is None:
            get_logger().warning(
                "DefaultModelAdapter.get_adapter_config_for_subgraph: 未设置 model，返回空列表。"
                "请在调用前由 Processor 调用 adapter.set_model(model)。"
            )
            return []
        try:
            input_to_linear, output_to_layernorm = collect_shared_input_modules(model, llm_dummy_forward)
            subgraphs_list: List[AdapterConfig] = []
            for input_tensor, consumer_modules in input_to_linear.items():
                producer = output_to_layernorm.get(input_tensor)
                if producer is None:
                    continue
                source_name = producer.name
                target_names = [m.name for m in consumer_modules]

                if is_layernorm(producer):
                    subgraphs_list.append(
                        AdapterConfig(
                            subgraph_type="norm-linear",
                            mapping=MappingConfig(source=source_name, targets=target_names),
                        )
                    )
            return subgraphs_list
        except Exception as e:  # noqa: BLE001
            get_logger().warning(
                "DefaultModelAdapter auto-detect subgraph structure failed: %s, returning empty config.", e
            )
            return []

