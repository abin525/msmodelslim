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
from pathlib import Path
from typing import Optional, Literal, List, Tuple, Type

import torch

from msmodelslim.core.quant_service.dataset_loader_infra import DatasetLoaderInfra
from msmodelslim.core.const import RunnerType, DeviceType
from msmodelslim.core.context import ContextFactory, ContextManager
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.core.runner.pipeline_parallel_runner import PPRunner
from msmodelslim.model import IModel
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError, ConfigError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.seed import seed_all
from .quant_config import ModelslimV1MultiStageQuantConfig
from ..interface import BaseQuantConfig, QuantServiceConfig, IQuantService


class ModelslimV1MultiStageQuantServiceConfig(QuantServiceConfig):
    """modelslim_v1_multi_stage 量化服务配置，用于插件选择与 QuantService 初始化。"""
    apiversion: Literal["modelslim_v1_multi_stage"] = "modelslim_v1_multi_stage"


@logger_setter(prefix='msmodelslim.core.quant_service.modelslim_v1_multi_stage')  # 4-level: msmodelslim.core.quant_service.modelslim_v1_multi_stage
class ModelslimV1MultiStageQuantService(IQuantService):
    backend_name: str = "modelslim_v1_multi_stage"
    def __init__(self,
                 quant_service_config: ModelslimV1MultiStageQuantServiceConfig,
                 dataset_loader: DatasetLoaderInfra,
                 **kwargs):
        self.quant_service_config = quant_service_config
        self.dataset_loader = dataset_loader

    @staticmethod
    def _choose_runner_type(quant_config: ModelslimV1MultiStageQuantConfig,
                            model_adapter: PipelineInterface,
                            device_indices: Optional[List[int]] = None) -> Literal[
        RunnerType.MODEL_WISE, RunnerType.LAYER_WISE]:
        """根据模型和配置确定使用的pipeline类型。

        Args:
            quant_config: 量化配置
            model_adapter: 模型适配器

        Returns:
            Literal['model_wise', 'layer_wise']: 确定的pipeline类型
        """
        if quant_config.spec.runner == RunnerType.MODEL_WISE:
            get_logger().info("Model-wise runner detected, using model-wise pipeline.")
            return RunnerType.MODEL_WISE

        if quant_config.spec.runner == RunnerType.LAYER_WISE:
            get_logger().info("Layer-wise runner detected, using layer-wise pipeline.")
            return RunnerType.LAYER_WISE

        if quant_config.spec.runner == RunnerType.DP_LAYER_WISE:
            get_logger().info("Distributed layer-wise runner detected, using distributed layer-wise pipeline.")
            return RunnerType.DP_LAYER_WISE

        if quant_config.spec.runner == RunnerType.AUTO and device_indices is not None and len(device_indices) > 1:
            get_logger().info("multi device configuration detected, using distributed layer-wise pipeline.")
            return RunnerType.DP_LAYER_WISE

        get_logger().info("Runner type not detected, using layer-wise pipeline.")
        return RunnerType.LAYER_WISE

    def _get_dataset_for_stage(self, dataset_name: str) -> List[str]:
        """获取阶段使用的数据集（每阶段单独显式指定 dataset 名称）。"""
        get_logger().info("Loading dataset: %s", dataset_name)
        return self.dataset_loader.get_dataset_by_name(dataset_name)

    def quantize(
            self,
            quant_config: BaseQuantConfig,
            model_adapter: IModel,
            save_path: Optional[Path] = None,
            device: DeviceType = DeviceType.NPU,
            device_indices: Optional[List[int]] = None
    ):
        if not isinstance(quant_config, BaseQuantConfig):
            raise SchemaValidateError("task is NOT BaseQuantConfig",
                                      action="Please make sure the task is a BaseQuantConfig")
        if not isinstance(model_adapter, PipelineInterface):
            raise SchemaValidateError("model_adapter must be a PipelineInterface",
                                      action="Please make sure the model_adapter is a PipelineInterface")
        if save_path is not None and not isinstance(save_path, Path):
            raise SchemaValidateError("save_path must be a Path or None",
                                      action="Please make sure the save_path is a Path or None")
        if not isinstance(device, DeviceType):
            raise SchemaValidateError("device must be a DeviceType",
                                      action="Please make sure the device is a DeviceType")

        return self.quant_process(
            ModelslimV1MultiStageQuantConfig.from_base(quant_config),
            model_adapter, save_path, device, device_indices
        )

    def quant_process(self,
                      quant_config: ModelslimV1MultiStageQuantConfig,
                      model_adapter: PipelineInterface,
                      save_path: Optional[Path],
                      device: DeviceType = DeviceType.NPU,
                      device_indices: Optional[List[int]] = None,
                      ):
        # clear quant_model_path before quantization
        if save_path and save_path.exists():
            # 仅清理 safetensors 文件，保留其他文件与目录
            for item in save_path.iterdir():
                if item.is_file() and item.suffix == ".safetensors":
                    item.unlink()
            get_logger().info("Cleared safetensors under save_path: %s", save_path)

        common_seed = 42
        seed_all(seed=common_seed, mode=True)

        if device == DeviceType.NPU:
            # 如果使用npu进行量化需开启二进制编译，避免在线编译算子
            torch.npu.set_compile_mode(jit_compile=False)

        # spec.stage每阶段含 process 与 dataset
        stages = quant_config.spec.stage
        if not stages:
            raise ConfigError(
                "spec.stage must be a non-empty list",
                action="Configure at least one stage with process and dataset."
            )

        if save_path is not None:
            get_logger().info(f"==========QUANTIZATION: Prepare Persistence==========")
            for save_cfg in quant_config.spec.save:
                save_cfg.set_save_directory(save_path)
            get_logger().info(f"prepare Persistence to {save_path} success")

        # 多阶段调度：对每个阶段，先遍历所有层执行该阶段的处理器
        get_logger().info(f"==========QUANTIZATION: Run Multi-Stage Quantization==========")
        runner_type = self._choose_runner_type(quant_config, model_adapter, device_indices)
        is_distributed = (runner_type == RunnerType.DP_LAYER_WISE)
        ctx = ContextFactory().create(is_distributed=is_distributed)

        with ContextManager(ctx=ctx):
            for stage_idx, stage_cfg in enumerate(stages):
                get_logger().info(
                    "==========QUANTIZATION: Stage %s/%s==========",
                    stage_idx + 1,
                    len(stages),
                )

                # 选择 runner
                if runner_type == RunnerType.MODEL_WISE:
                    runner = PPRunner(adapter=model_adapter)
                elif runner_type == RunnerType.LAYER_WISE:
                    runner = LayerWiseRunner(adapter=model_adapter)
                elif runner_type == RunnerType.DP_LAYER_WISE:
                    from msmodelslim.core.runner.dp_layer_wise_runner import DPLayerWiseRunner
                    runner = DPLayerWiseRunner(adapter=model_adapter)
                else:
                    raise UnsupportedError("Invalid runner type",
                                           action="Please use RunnerType.MODEL_WISE or RunnerType.LAYER_WISE")

                # 添加该阶段的所有处理器
                for process_cfg in stage_cfg.process:
                    runner.add_processor(processor_cfg=process_cfg)

                # 最后一个阶段追加 save 处理器
                if stage_idx == len(stages) - 1 and save_path is not None:
                    for save_cfg in quant_config.spec.save:
                        runner.add_processor(processor_cfg=save_cfg)

                # 执行该阶段（该阶段使用自身 dataset）
                stage_dataset = self._get_dataset_for_stage(stage_cfg.dataset)
                runner.run(calib_data=stage_dataset, device=device, device_indices=device_indices)

        get_logger().info(f"==========QUANTIZATION: END==========")


def get_plugin() -> Tuple[Type[ModelslimV1MultiStageQuantServiceConfig], Type[ModelslimV1MultiStageQuantService]]:
    """
    获取 modelslim_v1_multi_stage 量化服务插件（返回配置类与组件类，由框架完成注册）。
    Returns:
        (ModelslimV1MultiStageQuantServiceConfig, ModelslimV1MultiStageQuantService) 元组
    """
    return ModelslimV1MultiStageQuantServiceConfig, ModelslimV1MultiStageQuantService

