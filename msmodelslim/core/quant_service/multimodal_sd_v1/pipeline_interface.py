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
    """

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

    @abstractmethod
    def set_model_args(self, override_model_config: object):
        raise ToDoError(f"This model does not support set_model_args.",
                        action="Please implement set_model_args for your model.")
