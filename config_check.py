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
"""
Standalone YAML config validation script for msModelSlim quantization configs.

This script is self-contained and does NOT depend on the msmodelslim package.
Users can copy this single file to validate their quantization YAML configs.

Usage:
    python config_check.py <config_yaml_path> [<config_yaml_path2> ...]

Examples:
    python config_check.py config.yaml
    python config_check.py config1.yaml config2.yaml
    python config_check.py --help
"""

import argparse
import logging
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Type, Union

import yaml
from pydantic import (
    BaseModel, ConfigDict, Field, AfterValidator, ValidationError,
    field_validator, model_validator,
)
from typing_extensions import Annotated, Literal, Self

# ============================================================================
# Logging
# ============================================================================
logger = logging.getLogger("config_check")
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(_handler)
logger.setLevel(logging.INFO)

# ============================================================================
# Enums (inlined from msmodelslim.core.const)
# ============================================================================


class RunnerType(str, Enum):
    AUTO = "auto"
    MODEL_WISE = "model_wise"
    LAYER_WISE = "layer_wise"
    DP_LAYER_WISE = "dp_layer_wise"


# ============================================================================
# Validation helpers (inlined from msmodelslim.utils.validation.value)
# ============================================================================


def _validate_str_length(input_str: str, str_name: str = "string", max_len: int = 200) -> None:
    if not isinstance(max_len, int) or max_len <= 0:
        raise ValueError(f"max_len must be a positive integer, current value: {max_len!r}.")
    if len(input_str) > max_len:
        raise ValueError(
            f"The length of {str_name} should be less than {max_len}.",
        )


def _greater_than_zero(v: Any, param_name: str = "value") -> Any:
    if not isinstance(v, (float, int, Decimal)) or v <= 0:
        raise ValueError(f"{param_name} must be int/float/Decimal, and value need greater than 0")
    return v


def _in_range(v: Any, param_name: str = "value", min_val: Any = None, max_val: Any = None) -> Any:
    if not isinstance(v, (int, float, Decimal)):
        raise ValueError(f"{param_name} must be a number (int, float, Decimal), got {type(v).__name__}")
    if min_val is not None and v < min_val:
        raise ValueError(f"{param_name} must be greater than or equal to {min_val}, got {v}")
    if max_val is not None and v > max_val:
        raise ValueError(f"{param_name} must be less than or equal to {max_val}, got {v}")
    return v


def _non_empty_string(v: str, field_name: str = "value") -> str:
    if v is None:
        raise ValueError(f"{field_name} must not be null")
    if not str(v).strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return v


# Pydantic AfterValidator wrappers


def _validate_str_length_factory(max_len: int = 200):
    def validator(v: str, info: Any) -> str:
        field_name = getattr(info, 'field_name', None) or "string"
        _validate_str_length(v, str_name=field_name, max_len=max_len)
        return v
    return validator


def _greater_than_zero_pv(v: Any, info: Any) -> Any:
    field_name = getattr(info, 'field_name', None) or "value"
    return _greater_than_zero(v, param_name=field_name)


def _in_range_factory(min_val: Any = None, max_val: Any = None):
    def validator(v: Any, info: Any) -> Any:
        field_name = getattr(info, 'field_name', None) or "value"
        return _in_range(v, param_name=field_name, min_val=min_val, max_val=max_val)
    return validator


def _non_empty_string_pv(v: str, info: Any) -> str:
    field_name = getattr(info, 'field_name', None) or "value"
    return _non_empty_string(v, field_name=field_name)


# ============================================================================
# Pydantic data models (self-contained, mirrors msmodelslim config classes)
# ============================================================================


class LabelConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    w_bit: Optional[Annotated[int, AfterValidator(_greater_than_zero_pv)]] = None
    a_bit: Optional[Annotated[int, AfterValidator(_greater_than_zero_pv)]] = None
    is_sparse: bool = False
    kv_cache: bool = False


class Metadata(BaseModel):
    config_id: Annotated[str, AfterValidator(_validate_str_length_factory())] = 'Unknown'
    score: Annotated[float, AfterValidator(_in_range_factory(min_val=0))] = 100.0
    label: LabelConfig = Field(default_factory=LabelConfig)
    verified_model_types: List[Annotated[str, AfterValidator(_validate_str_length_factory())]] = Field(
        default_factory=list
    )
    verified_tags: Dict[str, List[List[str]]] = Field(default_factory=dict)


class PriorStageConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    process: list = Field(default_factory=list)
    dataset: Optional[Annotated[str, AfterValidator(_validate_str_length_factory(max_len=4096))]] = None


class V1ServiceConfig(BaseModel):
    """Standalone version of ModelslimV1ServiceConfig.

    Uses extra='allow' because processor/save plugin configs are not known
    to this standalone script. Known fields are validated strictly.
    """
    model_config = ConfigDict(extra='allow')
    runner: RunnerType = RunnerType.AUTO
    prior: List[PriorStageConfig] = Field(default_factory=list)
    process: list = Field(default_factory=list)
    save: list = Field(default_factory=list)
    dataset: Annotated[str, AfterValidator(_validate_str_length_factory(max_len=4096))] = 'mix_calib.jsonl'

    @field_validator('process', 'save')
    @classmethod
    def _validate_list_items(cls, v: list) -> list:
        for i, item in enumerate(v):
            if not isinstance(item, dict):
                raise ValueError(f"Each item must be a dict, got {type(item).__name__} at index {i}")
            if 'type' not in item:
                raise ValueError(f"Each item must have a 'type' field, missing at index {i}")
        return v


class VLMServiceConfig(V1ServiceConfig):
    runner: RunnerType = RunnerType.LAYER_WISE
    default_text: str = Field(default="Describe this image in detail.")

    @field_validator('default_text')
    @classmethod
    def _validate_default_text(cls, v: str) -> str:
        return _non_empty_string(v, "default_text")


class DumpConfig(BaseModel):
    enable_dump: bool = Field(default=True)
    capture_mode: Literal["args"] = Field(default="args")
    dump_data_dir: str = Field(default="")


class MultimodalSDConfig(BaseModel):
    model_config = ConfigDict(extra='allow')
    dump_config: DumpConfig = Field(default_factory=DumpConfig)


class SDServiceConfig(V1ServiceConfig):
    runner: RunnerType = RunnerType.LAYER_WISE
    multimodal_sd_config: Union[Dict[str, Any], MultimodalSDConfig] = Field(
        default_factory=lambda: MultimodalSDConfig().model_dump()
    )

    @model_validator(mode='after')
    def _normalize_sd_config(self) -> Self:
        if isinstance(self.multimodal_sd_config, dict):
            self.multimodal_sd_config = MultimodalSDConfig(**self.multimodal_sd_config)
        return self


# ---- Top-level quant config models ----

class BaseQuantConfig(BaseModel):
    apiversion: str = "Unknown"
    spec: Any = Field(default_factory=dict)
    metadata: Optional[Metadata] = None
    model_config = ConfigDict(extra='allow')


class V0QuantSpec(BaseModel):
    """v0 spec: all fields optional, extra allowed."""
    model_config = ConfigDict(extra='allow')
    anti_cfg: Optional[dict] = None
    anti_params: Optional[dict] = None
    calib_cfg: Optional[dict] = None
    calib_params: Optional[dict] = None
    calib_save_params: Optional[dict] = None
    batch_size: int = 4
    anti_dataset: Optional[str] = None
    calib_dataset: Optional[str] = None


class V0QuantConfig(BaseQuantConfig):
    apiversion: Literal["modelslim_v0"] = "modelslim_v0"
    spec: V0QuantSpec = Field(default_factory=V0QuantSpec)


class V1QuantConfig(BaseQuantConfig):
    apiversion: Literal["modelslim_v1"] = "modelslim_v1"
    spec: V1ServiceConfig


class VLMQuantConfig(BaseQuantConfig):
    apiversion: Literal["multimodal_vlm_modelslim_v1"] = "multimodal_vlm_modelslim_v1"
    spec: VLMServiceConfig


class SDQuantConfig(BaseQuantConfig):
    apiversion: Literal["multimodal_sd_modelslim_v1"] = "multimodal_sd_modelslim_v1"
    spec: SDServiceConfig


class PracticeConfig(BaseQuantConfig):
    metadata: Metadata = Field(default_factory=Metadata)


# ---- Registry ----

_QUANT_CONFIG_REGISTRY: Dict[str, Type[BaseQuantConfig]] = {
    'modelslim_v0': V0QuantConfig,
    'modelslim_v1': V1QuantConfig,
    'multimodal_vlm_modelslim_v1': VLMQuantConfig,
    'multimodal_sd_modelslim_v1': SDQuantConfig,
}

# ============================================================================
# Detailed suggestions per field
# ============================================================================

_VALID_APIVERSIONS = list(_QUANT_CONFIG_REGISTRY.keys())
_VALID_RUNNER_TYPES = [e.value for e in RunnerType]
_VALID_PROCESSOR_TYPES = [
    "linear_quant", "smooth_quant", "iter_smooth", "awq",
    "flex_smooth_quant", "flex_awq_ssz", "kv_smooth",
    "float_sparse", "adapt_rotation", "flatquant",
    "quarot", "online_quarot", "autoround_quant", "fa3_quant",
    "group", "module_func", "load",
    "unary_analysis", "binary_analysis",
    "binary_operator_model_wise", "binary_operator_layer_wise",
    "dynamic_cache",
]
_VALID_SAVER_TYPES = ["ascendv1_saver", "mindie_format_saver"]
_VALID_LABEL_KEYS = ["w_bit", "a_bit", "is_sparse", "kv_cache"]


def _build_field_suggestions() -> Dict[str, str]:
    """Build a lookup of field-path -> detailed suggestion string."""
    processor_list = ", ".join(_VALID_PROCESSOR_TYPES)
    saver_list = ", ".join(_VALID_SAVER_TYPES)
    return {
        # ---- Top-level ----
        "apiversion": (
            f"Must be one of: {', '.join(_VALID_APIVERSIONS)}. "
            "This field determines which configuration schema is used."
        ),

        # ---- metadata ----
        "metadata": "Must be a dict containing config_id, score, label, verified_model_types, etc.",
        "metadata.config_id": "A string identifier for this config, max 200 characters. E.g. 'Qwen3-32B W8A8'.",
        "metadata.score": "A numeric score (>= 0) used to rank configs. Higher is better. E.g. 90.",
        "metadata.verified_model_types": "A list of model type strings this config has been verified on. E.g. ['Qwen3-30B'].",
        "metadata.verified_model_types.*": "Each model type must be a string, max 200 characters.",
        "metadata.verified_tags": "A dict mapping model_type to list of tag scenarios. E.g. {'Qwen3-30B': [['MindIE','Atlas_A2_Inference']]}.",

        # ---- metadata.label ----
        "metadata.label": (
            f"A dict with quantization label fields. "
            f"Allowed keys: {', '.join(_VALID_LABEL_KEYS)}."
        ),
        "metadata.label.w_bit": "Weight quantization bit width. Must be a positive integer. E.g. 4, 8, 16.",
        "metadata.label.a_bit": "Activation quantization bit width. Must be a positive integer. E.g. 4, 8, 16.",
        "metadata.label.is_sparse": "Whether this config uses sparse quantization. Must be a boolean (true/false).",
        "metadata.label.kv_cache": "Whether this config quantizes KV cache. Must be a boolean (true/false).",

        # ---- spec (v1) ----
        "spec": "The quantization specification dict.",
        "spec.runner": (
            f"Execution runner type. Must be one of: {', '.join(_VALID_RUNNER_TYPES)}. "
            "'auto' lets the tool choose automatically."
        ),
        "spec.dataset": "Path to calibration dataset file (string, max 4096 characters). E.g. 'mix_calib.jsonl'.",
        "spec.prior": "A list of prior stage configs. Each item must be a dict with 'process' (list) and optionally 'dataset' (string).",
        "spec.process": (
            f"A list of processor configs. Each item must be a dict with a 'type' field. "
            f"Valid processor types: {processor_list}."
        ),
        "spec.save": (
            f"A list of saver configs. Each item must be a dict with a 'type' field. "
            f"Valid saver types: {saver_list}."
        ),

        # ---- spec (v0) ----
        "spec.batch_size": "Batch size for calibration. Must be a positive integer. Default: 4.",
        "spec.anti_cfg": "Anti-outlier configuration dict.",
        "spec.anti_params": "Anti-outlier parameters dict.",
        "spec.calib_cfg": "Calibration configuration dict.",
        "spec.calib_params": "Calibration parameters dict.",
        "spec.calib_save_params": "Calibration save parameters dict.",
        "spec.anti_dataset": "Path to anti-outlier dataset (string).",
        "spec.calib_dataset": "Path to calibration dataset (string).",

        # ---- spec.prior items ----
        "spec.prior.*": "Each prior stage must be a dict with 'process' (list) and optionally 'dataset' (string, max 4096 chars).",
        "spec.prior.*.process": "A list of processor configs for this prior stage.",
        "spec.prior.*.dataset": "Optional dataset path for this prior stage (string, max 4096 chars).",

        # ---- multimodal_vlm ----
        "spec.default_text": "Default prompt text for image-only calibration data. Must be a non-empty string.",
    }


_FIELD_SUGGESTIONS = _build_field_suggestions()


def _lookup_suggestion(loc_tuple: tuple) -> str:
    """Find the best matching suggestion for a field location tuple.

    Tries exact match first, then progressively shorter prefixes.
    Replaces numeric indices with '*' for wildcard matching.
    """
    # Build candidate keys: try exact, then wildcard variants
    parts = [str(x) for x in loc_tuple]
    candidates = []

    # Exact path
    exact = ".".join(parts)
    candidates.append(exact)

    # Wildcard variants: replace each numeric segment with '*'
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].isdigit():
            wildcard = parts[:i] + ["*"] + parts[i + 1:]
            candidates.append(".".join(wildcard))

    # Try each candidate
    for candidate in candidates:
        if candidate in _FIELD_SUGGESTIONS:
            return _FIELD_SUGGESTIONS[candidate]

    # Try progressively shorter prefixes
    for length in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:length])
        if prefix in _FIELD_SUGGESTIONS:
            return _FIELD_SUGGESTIONS[prefix]
        # Also try wildcard prefix
        wildcard_parts = []
        for j in range(length):
            wildcard_parts.append("*" if parts[j].isdigit() else parts[j])
        wildcard_prefix = ".".join(wildcard_parts)
        if wildcard_prefix in _FIELD_SUGGESTIONS:
            return _FIELD_SUGGESTIONS[wildcard_prefix]

    return ""


# ============================================================================
# Error extraction
# ============================================================================


@dataclass
class ConfigCheckError:
    error_type: str
    location: str
    message: str
    suggestion: str = ""


@dataclass
class ConfigCheckResult:
    passed: bool
    config_path: str
    errors: List[ConfigCheckError] = field(default_factory=list)


def _collect_errors(exc: ValidationError, errors: List[ConfigCheckError], seen: set, prefix: tuple):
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
                    msg = Exception.__str__(inner_exc)
                    suggestion = _lookup_suggestion(loc)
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
                suggestion = _lookup_suggestion(loc)
                errors.append(ConfigCheckError(
                    error_type="error",
                    location=".".join(str(x) for x in loc),
                    message=err.get('msg', ''),
                    suggestion=suggestion,
                ))


# ============================================================================
# Core validation logic
# ============================================================================


def check_quant_config(config_path: str) -> ConfigCheckResult:
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
    except FileNotFoundError:
        return ConfigCheckResult(
            passed=False, config_path=config_path,
            errors=[ConfigCheckError(
                error_type="error", location="root",
                message=f"File not found: {config_path}",
                suggestion="Please check that the file path is correct and the file exists.",
            )],
        )
    except yaml.YAMLError as e:
        return ConfigCheckResult(
            passed=False, config_path=config_path,
            errors=[ConfigCheckError(
                error_type="error", location="root",
                message=f"Invalid YAML format: {e}",
                suggestion="Please check the YAML syntax. Common issues: incorrect indentation, missing colons, unclosed quotes.",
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

    if not isinstance(config_data, dict):
        return ConfigCheckResult(
            passed=False, config_path=config_path,
            errors=[ConfigCheckError(
                error_type="error", location="root",
                message="Config file must be a dictionary structure",
                suggestion="The YAML file must contain a top-level dict with at least 'apiversion' and 'spec' keys.",
            )],
        )

    apiversion = config_data.get('apiversion', 'Unknown')
    config_class = _QUANT_CONFIG_REGISTRY.get(apiversion)
    if config_class is None:
        return ConfigCheckResult(
            passed=False, config_path=config_path,
            errors=[ConfigCheckError(
                error_type="error", location="apiversion",
                message=f"Unknown apiversion '{apiversion}'",
                suggestion=(
                    f"Must be one of: {', '.join(_VALID_APIVERSIONS)}. "
                    "This field determines which configuration schema is used."
                ),
            )],
        )

    errors: List[ConfigCheckError] = []
    seen: set = set()
    try:
        config_class.model_validate(config_data)
    except ValidationError as e:
        _collect_errors(e, errors, seen, prefix=())

    if errors:
        return ConfigCheckResult(passed=False, config_path=config_path, errors=errors)
    return ConfigCheckResult(passed=True, config_path=config_path)


# ============================================================================
# Display
# ============================================================================


def display_result(result: ConfigCheckResult):
    if result.passed:
        logger.info(f"[{result.config_path}] PASSED")
        return

    errors = result.errors
    logger.error(f"[{result.config_path}] FAILED, {len(errors)} error{'s' if len(errors) > 1 else ''}")

    type_width = max(4, max((len(e.error_type) for e in errors), default=0))
    loc_width = max(3, max((len(e.location) for e in errors), default=0))
    msg_width = max(3, max((len(e.message) for e in errors), default=0))
    sug_width = max(9, max((len(e.suggestion) for e in errors), default=0))

    logger.error(
        f"{'type':<{type_width}}  {'loc':<{loc_width}}  "
        f"{'msg':<{msg_width}}  {'suggestion':<{sug_width}}"
    )
    for err in errors:
        logger.error(
            f"{err.error_type:<{type_width}}  {err.location:<{loc_width}}  "
            f"{err.message:<{msg_width}}  {err.suggestion:<{sug_width}}"
        )


# ============================================================================
# CLI entry point
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        prog='config_check',
        description='Validate msModelSlim quantization config YAML files.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Supported apiversions:
  modelslim_v0                  Basic quantization config
  modelslim_v1                  V1 quantization config
  multimodal_vlm_modelslim_v1   Multimodal VLM quantization config
  multimodal_sd_modelslim_v1    Multimodal SD quantization config

Examples:
  python config_check.py config.yaml
  python config_check.py config1.yaml config2.yaml
        """,
    )
    parser.add_argument(
        'config_paths',
        nargs='+',
        help='Path(s) to quantization config YAML file(s) to validate',
    )

    args = parser.parse_args()

    all_passed = True
    for config_path in args.config_paths:
        result = check_quant_config(config_path)
        display_result(result)
        if not result.passed:
            all_passed = False

    sys.exit(0 if all_passed else 1)


if __name__ == '__main__':
    main()
