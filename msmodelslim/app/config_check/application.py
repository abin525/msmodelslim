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
from typing import Dict, Type, List

from pydantic import ValidationError
from msmodelslim.core.quant_service.interface import BaseQuantConfig
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.security import yaml_safe_load
from msmodelslim.utils.logging import get_logger
from msmodelslim.app.config_check.result_displayer_infra import ConfigCheckError, ConfigCheckResult

_QUANT_CONFIG_REGISTRY: Dict[str, Type[BaseQuantConfig]] = {}


def register_quant_config(apiversion: str, config_class: Type[BaseQuantConfig]):
    """注册量化配置类"""
    _QUANT_CONFIG_REGISTRY[apiversion] = config_class
    get_logger().debug(f"Registered quant config: {apiversion} -> {config_class.__name__}")


def get_quant_config_class(apiversion: str) -> Type[BaseQuantConfig]:
    """根据 apiversion 获取配置类，未找到时抛出 SchemaValidateError"""
    _ensure_configs_registered()
    if apiversion in _QUANT_CONFIG_REGISTRY:
        return _QUANT_CONFIG_REGISTRY[apiversion]
    raise SchemaValidateError(
        f"Unknown apiversion '{apiversion}'",
        action=f"Supported apiversions: {list(_QUANT_CONFIG_REGISTRY.keys())}"
    )


def _ensure_configs_registered():
    """延迟加载：首次使用时注册所有配置类"""
    if not _QUANT_CONFIG_REGISTRY:
        from msmodelslim.core.quant_service.modelslim_v1.quant_config import ModelslimV1QuantConfig
        from msmodelslim.core.quant_service.modelslim_v0.quant_config import ModelslimV0QuantConfig
        from msmodelslim.core.quant_service.multimodal_vlm_v1.quant_config import MultimodalVLMModelslimV1QuantConfig
        from msmodelslim.core.quant_service.multimodal_sd_v1.quant_config import MultimodalSDModelslimV1QuantConfig

        register_quant_config('modelslim_v1', ModelslimV1QuantConfig)
        register_quant_config('modelslim_v0', ModelslimV0QuantConfig)
        register_quant_config('multimodal_vlm_modelslim_v1', MultimodalVLMModelslimV1QuantConfig)
        register_quant_config('multimodal_sd_modelslim_v1', MultimodalSDModelslimV1QuantConfig)


_SUGGESTIONS = {
    'missing': "This field is required. Please add it to your config.",
    'string_type': "This field must be a string.",
    'int_type': "This field must be an integer.",
    'float_type': "This field must be a float.",
    'bool_type': "This field must be a boolean.",
    'list_type': "This field must be a list.",
    'dict_type': "This field must be a dict.",
    'extra_forbid': "This field is not allowed. Please remove it.",
    'enum': "Please check the allowed values for this field.",
    'string_too_long': "Please shorten this string value.",
    'int_parsing': "This field must be an integer.",
    'float_parsing': "This field must be a number.",
}


def _extract_errors(validation_error: ValidationError) -> List[ConfigCheckError]:
    """从 Pydantic ValidationError 递归提取所有原始错误"""
    errors = []
    seen = set()
    _collect_errors(validation_error, errors, seen, prefix=())
    return errors


def _collect_errors(exc, errors: List[ConfigCheckError], seen: set, prefix: tuple):
    """递归收集 ValidationError 中的所有错误，保留完整路径前缀"""
    if not isinstance(exc, ValidationError):
        return

    for err in exc.errors():
        error_type = err.get('type', '')
        loc = prefix + tuple(err.get('loc', ()))

        if 'value_error' in error_type:
            inner_exc = err.get('ctx', {}).get('error')
            if isinstance(inner_exc, ValueError):
                cause = inner_exc.__cause__
                if isinstance(cause, ValidationError):
                    _collect_errors(cause, errors, seen, prefix=loc)
                    continue

                key = (loc, error_type)
                if key not in seen:
                    seen.add(key)
                    # 使用 Exception.__str__ 获取原始消息，避免 SchemaValidateError 的格式化
                    msg = Exception.__str__(inner_exc)
                    suggestion = getattr(inner_exc, 'action', '') or ''
                    errors.append(ConfigCheckError(
                        error_type="error",
                        location=".".join(str(x) for x in loc),
                        message=msg,
                        suggestion=suggestion,
                    ))
        else:
            key = (loc, error_type)
            if key not in seen:
                seen.add(key)
                errors.append(ConfigCheckError(
                    error_type="error",
                    location=".".join(str(x) for x in loc),
                    message=err.get('msg', ''),
                    suggestion=_SUGGESTIONS.get(error_type, ''),
                ))


class ConfigCheckApplication:

    def check_quant_config(self, config_path: str) -> ConfigCheckResult:
        """校验量化配置 YAML 文件格式

        调用 Pydantic 编译验证器验证配置。
        由于 SchemaValidateError 继承 ValueError，Pydantic 编译验证器能捕获它
        并继续验证其他字段，从而收集所有字段的错误。
        最终的 SchemaValidateError.__cause__ 包含收集了所有错误的 ValidationError。

        Args:
            config_path: 配置文件路径

        Returns:
            ConfigCheckResult，包含 passed 和 errors
        """
        try:
            config_data = yaml_safe_load(config_path)

            if not isinstance(config_data, dict):
                return ConfigCheckResult(
                    passed=False, config_path=config_path,
                    errors=[ConfigCheckError(
                        error_type="error", location="root",
                        message="Config file must be a dictionary structure",
                    )],
                )

            apiversion = config_data.get('apiversion', 'Unknown')
            config_class = get_quant_config_class(apiversion)

            # 调用编译验证器验证（会触发 patched __init__，抛出 SchemaValidateError，
            # 但 SchemaValidateError 继承 ValueError，编译验证器捕获它并继续验证其他字段）
            config_class.__pydantic_validator__.validate_python(config_data)

            return ConfigCheckResult(passed=True, config_path=config_path)

        except ValidationError as e:
            return ConfigCheckResult(
                passed=False, config_path=config_path,
                errors=_extract_errors(e),
            )
        except SchemaValidateError as e:
            return ConfigCheckResult(
                passed=False, config_path=config_path,
                errors=[ConfigCheckError(
                    error_type="error", location="root",
                    message=str(e),
                )],
            )
        except Exception as e:
            return ConfigCheckResult(
                passed=False, config_path=config_path,
                errors=[ConfigCheckError(
                    error_type="error", location="root",
                    message=str(e),
                )],
            )
