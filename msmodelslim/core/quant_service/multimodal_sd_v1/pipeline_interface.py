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

from abc import abstractmethod
from typing import Optional

from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.utils.exception import ToDoError
from msmodelslim.core.quant_service.dataset_loader_infra import DatasetLoaderInfra


class MultimodalPipelineInterface(PipelineInterface):
    """
    Interface for the multimodal pipeline inference.
    Multimodal has non transformer part, so we need to handle the non transformer part.
    """

    @abstractmethod
    def run_calib_inference(self):
        raise ToDoError(f"This model does not support run_calib_inference.",
                        action="Please implement run_calib_inference for your model.")

    @abstractmethod
    def apply_quantization(self, quant_model_func):
        """
        应用模型量化的抽象方法，子类需实现具体逻辑

        参数:
            quant_model_func: 量化函数（即api中的quant_model函数）
            quant_config: 量化配置对象
            calib_data: 校准数据
        """
        raise ToDoError(f"This model does not support apply_quantization.",
                        action="Please implement apply_quantization for your model.")

    @abstractmethod
    def load_pipeline(self):
        raise ToDoError(f"This model does not support load_pipeline.",
                        action="Please implement load_pipeline for your model.")

    @abstractmethod
    def set_model_args(self, override_model_config: object):
        raise ToDoError(f"This model does not support set_model_args.",
                        action="Please implement set_model_args for your model.")

    def set_dataset_loader(self, dataset_loader: Optional[DatasetLoaderInfra] = None):
        """
        可选方法：为需要 dataset_loader 的 adapter 提供注入入口。

        - 默认实现为 no-op，兼容旧 adapter 。
        """
        pass
