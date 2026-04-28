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

from typing import Dict

from pydantic import ValidationError
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.security import yaml_safe_load
from msmodelslim.utils.logging import get_logger
from msmodelslim.app.config_check.result_displayer_infra import ConfigCheckResult, ConfigCheckResultDisplayerInfra
from msmodelslim.infra.logging_config_check_result_displayer import LoggingConfigCheckResultDisplayer

_QUANT_CONFIG_REGISTRY: Dict[str, type] = {}


def register_quant_config(apiversion: str, config_class: type):
    """注册量化配置类到全局注册表"""
    _QUANT_CONFIG_REGISTRY[apiversion] = config_class
    get_logger().debug(f"Registered quant config for apiversion '{apiversion}': {config_class.__name__}")


def get_quant_config_class(apiversion: str) -> type:
    """根据 apiversion 获取量化配置类"""
    _ensure_configs_registered()
    if apiversion in _QUANT_CONFIG_REGISTRY:
        return _QUANT_CONFIG_REGISTRY[apiversion]
    raise SchemaValidateError(
        f"Unknown apiversion '{apiversion}'",
        action=f"Supported apiversions: {list(_QUANT_CONFIG_REGISTRY.keys())}"
    )


def _ensure_configs_registered():
    """确保所有配置类已注册"""
    if not _QUANT_CONFIG_REGISTRY:
        from msmodelslim.core.quant_service.modelslim_v1.quant_config import ModelslimV1QuantConfig
        from msmodelslim.core.quant_service.modelslim_v0.quant_config import ModelslimV0QuantConfig
        from msmodelslim.core.quant_service.multimodal_vlm_v1.quant_config import MultimodalVLMModelslimV1QuantConfig
        from msmodelslim.core.quant_service.multimodal_sd_v1.quant_config import MultimodalSDModelslimV1QuantConfig
        register_quant_config('modelslim_v1', ModelslimV1QuantConfig)
        register_quant_config('modelslim_v0', ModelslimV0QuantConfig)
        register_quant_config('multimodal_vlm_modelslim_v1', MultimodalVLMModelslimV1QuantConfig)
        register_quant_config('multimodal_sd_modelslim_v1', MultimodalSDModelslimV1QuantConfig)


class ConfigCheckApplication:

    def __init__(self, displayer: ConfigCheckResultDisplayerInfra = None):
        self.displayer = displayer or LoggingConfigCheckResultDisplayer()

    def _format_validation_errors(self, validation_error):
        error_messages = []
        for error in validation_error.errors():
            field_path = ".".join(str(loc) for loc in error['loc'])
            error_msg = f"Field '{field_path}': {error['msg']} (type: {error['type']})"
            error_messages.append(error_msg)
        return error_messages

    def check_quant_config(self, config_path):
        try:
            config_data = yaml_safe_load(config_path)

            if not isinstance(config_data, dict):
                error_messages = ["Config file must be a dictionary structure"]
                result = ConfigCheckResult(
                    passed=False,
                    config_path=config_path,
                    error_messages=error_messages
                )
                self.displayer.display_result(result)
                return False, error_messages[0]

            apiversion = config_data.get('apiversion', 'Unknown')
            config_class = get_quant_config_class(apiversion)
            config_class.model_validate(config_data)

            result = ConfigCheckResult(
                passed=True,
                config_path=config_path
            )
            self.displayer.display_result(result)
            return True, "Config validation passed"
        except SchemaValidateError as e:
            cause = e.__cause__
            if isinstance(cause, ValidationError):
                error_messages = self._format_validation_errors(cause)
                result = ConfigCheckResult(
                    passed=False,
                    config_path=config_path,
                    error_messages=error_messages
                )
                self.displayer.display_result(result)
                detailed_error = "Validation errors found:\n" + "\n".join(error_messages)
                return False, detailed_error
            error_messages = [str(e)]
            result = ConfigCheckResult(
                passed=False,
                config_path=config_path,
                error_messages=error_messages
            )
            self.displayer.display_result(result)
            return False, error_messages[0]
        except Exception as e:
            error_messages = [str(e)]
            result = ConfigCheckResult(
                passed=False,
                config_path=config_path,
                error_messages=error_messages
            )
            self.displayer.display_result(result)
            return False, error_messages[0]