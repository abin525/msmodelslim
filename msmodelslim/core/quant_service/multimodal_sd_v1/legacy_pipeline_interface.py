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

import os
from abc import abstractmethod
from pathlib import Path
from typing import Any, Dict

from torch import nn

from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.utils.cache import load_cached_data_for_models
from msmodelslim.utils.exception import ToDoError
from msmodelslim.utils.logging import get_logger


class LegacyMultimodalPipelineInterface(PipelineInterface):
    """
    主仓兼容的多模态生成 pipeline 接口（旧版）。

    供 flux1、wan2_1、wan2_2/model_adapter、qwen_image_edit 及基于主仓自行接入的新模型使用。
    与 ``pipeline_interface.MultimodalPipelineInterface`` 并存，由量化服务按适配器类型分发。
    """

    @abstractmethod
    def run_calib_inference(self):
        raise ToDoError(
            "This model does not support run_calib_inference.",
            action="Please implement run_calib_inference for your model.",
        )

    @abstractmethod
    def apply_quantization(self, quant_model_func):
        """
        应用模型量化的抽象方法，子类需实现具体逻辑。

        参数:
            quant_model_func: 量化函数（即 api 中的 quant_model 函数）
        """
        raise ToDoError(
            "This model does not support apply_quantization.",
            action="Please implement apply_quantization for your model.",
        )

    @abstractmethod
    def load_pipeline(self):
        raise ToDoError(
            "This model does not support load_pipeline.",
            action="Please implement load_pipeline for your model.",
        )

    @abstractmethod
    def set_model_args(self, override_model_config: object):
        raise ToDoError(
            "This model does not support set_model_args.",
            action="Please implement set_model_args for your model.",
        )

    def load_or_dump_calib_data(
        self,
        models: Dict[str, nn.Module],
        dump_config: Any,
        save_path: Path,
    ) -> Dict[str, Any]:
        """Load cached calib data or dump via ``run_calib_inference``.

        Default behavior matches the former inline logic in
        ``MultimodalSDModelslimV1QuantService._quant_process_legacy`` (enable_dump=True).
        Subclasses that hold large auxiliaries (e.g. T5/VAE) may override and release
        them after dump/cache completes — including on cache hit.
        """
        config_dump_data_dir = dump_config.dump_data_dir
        base_dir = config_dump_data_dir if config_dump_data_dir else save_path

        pth_file_path_list = {}
        for expert_name, _ in models.items():
            pth_file_path_list[expert_name] = os.path.join(
                base_dir,
                f"calib_data_{self.model_args.task_config}_{expert_name}.pth",
            )

        calib_data = load_cached_data_for_models(
            pth_file_path_list=pth_file_path_list,
            generate_func=self.run_calib_inference,
            models=models,
            dump_config=dump_config,
        )
        get_logger().info(f"prepare calib_data from {base_dir} success")
        return calib_data
