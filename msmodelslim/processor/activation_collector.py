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

from typing import Dict, List, Any, Literal

import torch
from torch import nn

from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.utils.logging import get_logger


class ActivationCollectorConfig(AutoProcessorConfig):
    """激活值收集器配置"""
    type: Literal["activation_collector"] = "activation_collector"


@QABCRegistry.register(dispatch_key=ActivationCollectorConfig, abc_class=AutoSessionProcessor)
class ActivationCollectorProcessor(AutoSessionProcessor):
    """
    激活值收集处理器。

    执行前向传播并保存每个模块的输入和输出激活值，用于调试或验证。
    """

    def __init__(self, model: nn.Module, config: ActivationCollectorConfig, adapter: Any = None, **kwargs):
        super().__init__(model)
        self.config = config
        self.activations: Dict[str, Dict[str, List[torch.Tensor]]] = {}

    def is_data_free(self) -> bool:
        return False

    def pre_run(self) -> None:
        """清空已收集的激活值"""
        self.activations.clear()
        get_logger().info("ActivationCollectorProcessor: Ready to collect activations.")

    def process(self, request: BatchProcessRequest) -> None:
        """执行前向并收集激活值"""
        # 调用父类执行前向，结果存入 request.outputs
        super().process(request)

        # 收集输入和输出
        module_name = request.name
        if module_name not in self.activations:
            self.activations[module_name] = {"inputs": [], "outputs": []}

        for i, data in enumerate(request.datas):
            args, _ = data
            # 保存输入
            if args and isinstance(args[0], torch.Tensor):
                self.activations[module_name]["inputs"].append(args[0].detach().cpu().clone())
            # 保存输出
            if i < len(request.outputs):
                out = request.outputs[i]
                if isinstance(out, torch.Tensor):
                    self.activations[module_name]["outputs"].append(out.detach().cpu().clone())
                elif isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor):
                    self.activations[module_name]["outputs"].append(out[0].detach().cpu().clone())

    def post_run(self) -> None:
        """输出统计信息"""
        get_logger().info(f"ActivationCollectorProcessor: Collected {len(self.activations)} modules.")
        for name, data in self.activations.items():
            get_logger().debug(f"  {name}: {len(data['inputs'])} inputs, {len(data['outputs'])} outputs")

    # ========== 数据访问接口 ==========

    def get_inputs(self, module_name: str) -> List[torch.Tensor]:
        """获取指定模块的输入激活值"""
        return self.activations.get(module_name, {}).get("inputs", [])

    def get_outputs(self, module_name: str) -> List[torch.Tensor]:
        """获取指定模块的输出激活值"""
        return self.activations.get(module_name, {}).get("outputs", [])

    def get_all(self) -> Dict[str, Dict[str, List[torch.Tensor]]]:
        """获取所有收集的激活值"""
        return self.activations

