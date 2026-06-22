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

from pathlib import Path
from typing import Optional, List, Set

from msmodelslim.core.const import DeviceType
from msmodelslim.core.quant_service import IQuantService
from msmodelslim.core.quant_service.interface import BaseQuantConfig
from msmodelslim.core.quant_service.mindspeed_qat_train_v1.config_detect import (
    MINDSPEED_QAT_TRAIN_APIVERSION,
)
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.exception_decorator import exception_catcher
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import yaml_safe_load
from msmodelslim.utils.validation.conversion import (
    convert_to_readable_file,
    convert_to_readable_dir,
    convert_to_writable_dir,
)
from msmodelslim.utils.validation.value import validate_str_length

SUPPORTED_QAT_APIVERSIONS: Set[str] = {MINDSPEED_QAT_TRAIN_APIVERSION}


@logger_setter("msmodelslim.app.qat")
class QATApplication:
    def __init__(self, quant_service: IQuantService):
        self.quant_service = quant_service

    @exception_catcher
    def qat(
        self,
        model_type: Optional[str],
        model_path: str,
        save_path: str,
        config_path: str,
        device_type: DeviceType = DeviceType.NPU,
        device_index: Optional[List[int]] = None,
        trust_remote_code: bool = False,
    ) -> None:
        for param_name, value in [("model_path", model_path), ("save_path", save_path), ("config_path", config_path)]:
            if not isinstance(value, str):
                raise SchemaValidateError(f"{param_name} must be a string, but got {type(value)}")
            validate_str_length(input_str=value, str_name=param_name)
        if model_type is not None:
            if not isinstance(model_type, str):
                raise SchemaValidateError(f"model_type must be a string, but got {type(model_type)}")
            validate_str_length(input_str=model_type, str_name="model_type")
        if not isinstance(device_type, DeviceType):
            raise SchemaValidateError(f"device_type must be a DeviceType, but got {type(device_type)}")
        if device_index is not None and not isinstance(device_index, list):
            raise SchemaValidateError(f"device_index must be a list or None, but got {type(device_index)}")
        if not isinstance(trust_remote_code, bool):
            raise SchemaValidateError(f"trust_remote_code must be bool, but got {type(trust_remote_code)}")

        model_path_obj = convert_to_readable_dir(model_path)
        save_path_obj = convert_to_writable_dir(save_path)
        config_path_obj = convert_to_readable_file(config_path)
        if not isinstance(model_path_obj, Path):
            raise SchemaValidateError(f"model_path must be Path after conversion, but got {type(model_path_obj)}")
        if not isinstance(save_path_obj, Path):
            raise SchemaValidateError(f"save_path must be Path after conversion, but got {type(save_path_obj)}")
        if not isinstance(config_path_obj, Path):
            raise SchemaValidateError(f"config_path must be Path after conversion, but got {type(config_path_obj)}")

        quant_config = self._load_qat_config(config_path_obj)
        if quant_config.apiversion not in SUPPORTED_QAT_APIVERSIONS:
            raise UnsupportedError(
                f"Unsupported qat apiversion: {quant_config.apiversion}",
                action=f"Please use one of: {sorted(SUPPORTED_QAT_APIVERSIONS)}",
            )

        model_adapter = BaseModelAdapter(
            model_type=model_type or "mindspeed_qat_train",
            model_path=model_path_obj,
            trust_remote_code=trust_remote_code,
        )

        get_logger().info("QAT with apiversion: %s", quant_config.apiversion)
        self.quant_service.quantize(
            quant_config=quant_config,
            model_adapter=model_adapter,
            save_path=save_path_obj,
            device=device_type,
            device_indices=device_index,
        )
        get_logger().info("===========SUCCESS===========")

    @staticmethod
    def _load_qat_config(config_path: Path) -> BaseQuantConfig:
        raw = yaml_safe_load(str(config_path))
        if not isinstance(raw, dict):
            raise SchemaValidateError("QAT config must be a YAML mapping with apiversion/spec")
        return BaseQuantConfig.model_validate(raw)

