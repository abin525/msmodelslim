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
from contextlib import AbstractContextManager
from typing import Any

from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.utils.exception import ToDoError


class MultimodalPipelineInterface(PipelineInterface):
    """
    Interface for the multimodal pipeline inference.
    Multimodal has non transformer part, so we need to handle the non transformer part.

    调用顺序（quant_process）::
        inference_config = model_adapter.build_inference_config(raw_yaml_dict)
        model_adapter.configure_runtime(inference_config)
        models = model_adapter.init_model(device)
        calib_data = model_adapter.inference_dump_calib_data(dataset, inference_config)
        with model_adapter.quantization_context():
            # 执行量化核心流程，例如 runner.run 等
            ...
 
    """

    @abstractmethod
    def build_inference_config(self, raw_config: object) -> Any:
        """
        YAML inference_config / 兼容 model_config → 各适配器专属强类型 InferenceConfig。
        仅做 schema 校验与类型转换，不加载权重、不构造 pipeline。
        """
        raise ToDoError(
            "This model does not support build_inference_config.",
            action="Please implement build_inference_config for your model.",
        )

    @abstractmethod
    def configure_runtime(self, inference_config: Any) -> None:
        """
        将已通过校验的 inference_config 落到适配器运行态（model_args 等）。
        不执行 generate / dump；pipeline 构造在 init_model 中完成。
        """
        raise ToDoError(
            "This model does not support configure_runtime.",
            action="Please implement configure_runtime for your model.",
        )

    @abstractmethod
    def inference_dump_calib_data(self, dataset: Any = None, inference_config: Any = None):
        raise ToDoError(
            "This model does not support inference_dump_calib_data.",
            action="Please implement inference_dump_calib_data for your model."
        )

    @abstractmethod
    def quantization_context(self) -> AbstractContextManager:
        """
        量化运行上下文（autocast、no_grad、no_sync、设备布置等）。

        当前专家模型与推理参数由量化服务在调用前写入 adapter（如 transformer、model_args），
        子类从 self 读取即可，无需额外入参。
        """
        raise ToDoError(
            "This model does not support quantization_context.",
            action="Please implement quantization_context for your model.",
        )

    def get_expert_adapter(self, expert_name: str) -> PipelineInterface:
        """
        获取某个 expert 对应的 runner adapter。
        默认返回 self（单 expert 或未拆分子适配器的模型）。
        """
        _ = expert_name
        return self

    def set_model_args(self, override_model_config: object) -> None:
        """迁移期兼容：等价于 build_inference_config + configure_runtime。"""
        self.configure_runtime(self.build_inference_config(override_model_config))
