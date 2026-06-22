#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import os
import subprocess  # nosec B404
import sys
from pathlib import Path
from typing import List, Literal, Optional

from msmodelslim.core.const import DeviceType
from msmodelslim.core.quant_service.dataset_loader_infra import DatasetLoaderInfra
from msmodelslim.model import IModel
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import logger_setter
from ..interface import BaseQuantConfig, IQuantService, QuantServiceConfig
from .quant_config import MindSpeedQATTrainQuantConfig


class MindSpeedQATTrainQuantServiceConfig(QuantServiceConfig):
    apiversion: Literal["mindspeed_qat_train_v1"] = "mindspeed_qat_train_v1"


@logger_setter(prefix="msmodelslim.core.quant_service.mindspeed_qat_train_v1")
class MindSpeedQATTrainQuantService(IQuantService):
    backend_name: str = "mindspeed_qat_train_v1"

    def __init__(
        self,
        quant_service_config: MindSpeedQATTrainQuantServiceConfig,
        dataset_loader: DatasetLoaderInfra,
        context_factory=None,
        debug_info_persistence=None,
        **kwargs,
    ):
        _ = context_factory, debug_info_persistence, kwargs
        self.quant_service_config = quant_service_config
        self.dataset_loader = dataset_loader

    def quantize(
        self,
        quant_config: BaseQuantConfig,
        model_adapter: IModel,
        save_path: Optional[Path] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        _ = device, device_indices
        if not isinstance(quant_config, BaseQuantConfig):
            raise SchemaValidateError(
                "task is NOT BaseQuantConfig", action="Please make sure the task is a BaseQuantConfig"
            )

        return self.quant_process(MindSpeedQATTrainQuantConfig.from_base(quant_config), model_adapter, save_path)

    def _build_training_args(
        self,
        quant_config: MindSpeedQATTrainQuantConfig,
        model_adapter: IModel,
        save_path: Optional[Path],
    ) -> List[str]:
        spec = quant_config.spec
        args: List[str] = []
        args.extend(spec.gpt_args)
        args.extend(spec.data_args)
        args.extend(spec.output_args)
        args.extend(spec.tune_args)
        args.extend(spec.qat_args)
        args.extend(spec.extra_args)

        if "--distributed-backend" not in args:
            args.extend(["--distributed-backend", spec.distributed_backend])

        load_path = spec.load if spec.load else str(model_adapter.model_path)
        if load_path:
            args.extend(["--load", load_path])

        save_value = spec.save if spec.save is not None else (str(save_path) if save_path is not None else None)
        if save_value:
            args.extend(["--save", save_value])
        return args

    def _build_torchrun_command(
        self,
        quant_config: MindSpeedQATTrainQuantConfig,
        model_adapter: IModel,
        save_path: Optional[Path],
    ) -> List[str]:
        _ = model_adapter
        spec = quant_config.spec
        dist = spec.distributed
        launcher_script = Path(__file__).with_name("launcher.py")

        cmd = [
            spec.torchrun_executable,
            "--nproc_per_node",
            str(dist.nproc_per_node),
            "--nnodes",
            str(dist.nnodes),
            "--node_rank",
            str(dist.node_rank),
            "--master_addr",
            str(dist.master_addr),
            "--master_port",
            str(dist.master_port),
            str(launcher_script),
            "--posttrain-script",
            spec.training_script,
            "--",
        ]
        cmd.extend(self._build_training_args(quant_config, model_adapter, save_path))
        return cmd

    def quant_process(
        self,
        quant_config: MindSpeedQATTrainQuantConfig,
        model_adapter: IModel,
        save_path: Optional[Path],
    ) -> None:
        cmd = self._build_torchrun_command(quant_config, model_adapter, save_path)
        env = os.environ.copy()
        env.update(quant_config.spec.env)
        env.setdefault("PYTHON_EXECUTABLE", sys.executable)

        cwd = quant_config.spec.working_directory if quant_config.spec.working_directory else None

        proc = subprocess.run(cmd, cwd=cwd, env=env, check=False)  # nosec B603
        if proc.returncode != 0:
            raise UnsupportedError(
                f"MindSpeed QAT training failed with exit code {proc.returncode}",
                action="Please check training logs and the generated torchrun command arguments.",
            )


def get_plugin():
    return MindSpeedQATTrainQuantServiceConfig, MindSpeedQATTrainQuantService
