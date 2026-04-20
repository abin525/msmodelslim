#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import copy
import os
from typing import Any, Dict, List, Literal

import torch
from pydantic import Field
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QDType, QScope, QScheme
from msmodelslim.format.interface import QuantFormatConfig
from msmodelslim.format.quant_format import QuantFormat
from msmodelslim.model import IModel
from msmodelslim.utils.logging import logger
from msmodelslim.utils.security import (
    get_valid_read_path,
    get_valid_write_path,
    json_safe_dump,
    json_safe_load,
    safe_copy_file,
)
from ..utils.safetensors import BufferedSafetensorsWriter, SafetensorsWriter

# 与 compressed-tensors.base / ModelCompressor.update_config 对齐
_QUANTIZATION_CONFIG_NAME = "quantization_config"
_SPARSITY_CONFIG_NAME = "sparsity_config"
_TRANSFORM_CONFIG_NAME = "transform_config"
_COMPRESSION_VERSION_NAME = "version"
_QUANTIZATION_METHOD_NAME = "quant_method"
_QUANTIZATION_METHOD_VALUE = "compressed-tensors"


class CompressedTensorsQuantFormatConfig(QuantFormatConfig):
    def set_save_directory(self, save_directory: str) -> None:
        self.save_directory = str(save_directory)

    type: Literal["save"] = "save"
    format: Literal["compressed_tensors"] = "compressed_tensors"
    save_directory: str = Field(default=".", exclude=True)
    part_file_size: int = 4


class CompressedTensorsQuantFormat(QuantFormat):
    """
    导出与 compressed-tensors / HF 兼容的布局（对齐 ModelCompressor 落盘形态）：

    - 分片：``model-00001-of-0000N.safetensors`` + ``model.safetensors.index.json``
      （由 :class:`BufferedSafetensorsWriter` 实现，与分片 safetensors 惯例一致）
    - 单文件：``part_file_size <= 0`` 时写 ``model.safetensors``（无 index）
    - ``config.json`` 内 ``quantization_config``：结构同 ``ModelCompressor.update_config``
    """

    _CT_COMPRESSION_VERSION: str = "0.13.0"
    _CT_ROOT_FORMAT: str = "int-quantized"
    _CT_GROUP_FORMAT: str = "int-quantized"
    _CT_TARGETS: List[str] = ["Linear"]
    _CT_IGNORE: List[str] = ["lm_head"]
    _EXPORT_EXTRA_DEBUG_TENSORS: bool = False

    def __init__(
        self,
        model: nn.Module,
        config: CompressedTensorsQuantFormatConfig,
        adapter: object,
        **kwargs: Dict[str, Any],
    ):
        super().__init__(model, config, adapter, **kwargs)
        self.config = config
        self.adapter: IModel = adapter
        self.save_directory = self._resolve_save_directory(config, adapter, kwargs)
        self.config.set_save_directory(self.save_directory)

        self._config_groups: Dict[str, Any] = {}

        if config.part_file_size > 0:
            self.safetensors_writer = BufferedSafetensorsWriter(
                logger=logger,
                max_gb_size=config.part_file_size,
                save_directory=self.save_directory,
                save_prefix="model",
            )
        else:
            self.safetensors_writer = SafetensorsWriter(
                logger=logger,
                file_path=os.path.join(self.save_directory, "model.safetensors"),
            )

    def support_distributed(self) -> bool:
        return False

    def merge_ranks(self) -> None:
        return

    def preprocess(self, request) -> None:
        del request
        return

    @staticmethod
    def _resolve_save_directory(
        config: CompressedTensorsQuantFormatConfig,
        adapter: object,
        kwargs: Dict[str, Any],
    ) -> str:
        if getattr(config, "save_directory", ".") not in ("", "."):
            return str(config.save_directory)

        for key in ("save_directory", "output_dir", "work_dir"):
            value = kwargs.get(key)
            if isinstance(value, str) and value.strip():
                return value

        model_path = getattr(adapter, "model_path", None)
        if isinstance(model_path, str) and model_path.strip():
            return model_path

        return "."

    def write_tensor(self, key: str, tensor: torch.Tensor):
        self.safetensors_writer.write(key, tensor)

    def finalize_export_outputs(self) -> None:
        self.safetensors_writer.close()
        self._copy_hf_side_files(self.adapter.model_path, self.save_directory)
        self._update_config_json()

    def _copy_hf_side_files(self, src_dir: str, dst_dir: str):
        if not isinstance(src_dir, str) or not os.path.isdir(src_dir):
            logger.warning("Skip side file copy: invalid model_path %r", src_dir)
            return
        os.makedirs(dst_dir, exist_ok=True)
        for file in os.listdir(src_dir):
            if file.endswith(".safetensors") or file.endswith(".index.json"):
                continue
            src_path = os.path.join(src_dir, file)
            if not os.path.isfile(src_path):
                continue
            dst_path = os.path.join(dst_dir, file)
            if os.path.abspath(src_path) == os.path.abspath(dst_path):
                continue
            safe_copy_file(src_path=src_path, dest_path=dst_path)

    def _update_config_json(self):
        config_path = os.path.join(self.save_directory, "config.json")
        if not os.path.exists(config_path):
            src_model_path = getattr(self.adapter, "model_path", None)
            if isinstance(src_model_path, str):
                src_config_path = os.path.join(src_model_path, "config.json")
                if os.path.exists(src_config_path):
                    safe_copy_file(src_path=src_config_path, dest_path=config_path)
            if not os.path.exists(config_path):
                logger.warning(
                    "config.json not found under %s, skip quantization_config update",
                    self.save_directory,
                )
                return

        config_path = get_valid_read_path(config_path)
        config_data = json_safe_load(config_path)
        if not isinstance(config_data, dict):
            raise ValueError("Invalid config.json content, expected dict")

        if not self._config_groups:
            logger.warning(
                "compressed-tensors: config_groups empty, quantization_config may be invalid for loaders"
            )

        config_data[_QUANTIZATION_CONFIG_NAME] = self._build_quantization_config()

        write_path = get_valid_write_path(config_path, extensions=[".json"])
        json_safe_dump(config_data, write_path, indent=2)
        logger.info("Updated compressed-tensors quantization_config in %s", write_path)

    def _quantization_config_body(self) -> Dict[str, Any]:
        """对应 ModelCompressor 中 model_dump(exclude=[\"quant_method\"]) 展开部分。"""
        return {
            "format": self._CT_ROOT_FORMAT,
            "quantization_status": "compressed",
            "global_compression_ratio": None,
            "kv_cache_scheme": None,
            "ignore": list(self._CT_IGNORE),
            "config_groups": self._config_groups,
        }

    def _build_quantization_config(self) -> Dict[str, Any]:
        """与 ModelCompressor.update_config 中 quantization_config 拼装方式一致。"""
        qconfig_data = self._quantization_config_body()
        return {
            _COMPRESSION_VERSION_NAME: self._CT_COMPRESSION_VERSION,
            _QUANTIZATION_METHOD_NAME: _QUANTIZATION_METHOD_VALUE,
            _SPARSITY_CONFIG_NAME: {},
            _TRANSFORM_CONFIG_NAME: {},
            **qconfig_data,
        }

    def update_config_group(
        self,
        *,
        group_format: str,
        targets: List[str],
        weights: Dict[str, Any],
        input_activations: Dict[str, Any],
        output_activations: Any,
    ) -> None:
        if not self._config_groups:
            self._config_groups = self._build_default_config_groups(
                group_format=group_format,
                targets=targets,
                weights=weights,
                input_activations=input_activations,
                output_activations=output_activations,
            )
            return

        for group in self._config_groups.values():
            if not isinstance(group, dict):
                continue
            group["format"] = group_format
            group["targets"] = copy.deepcopy(targets)
            group["weights"] = copy.deepcopy(weights)
            group["input_activations"] = copy.deepcopy(input_activations)
            group["output_activations"] = copy.deepcopy(output_activations)

    def _build_default_config_groups(
        self,
        *,
        group_format: str,
        targets: List[str],
        weights: Dict[str, Any],
        input_activations: Dict[str, Any],
        output_activations: Any,
    ) -> Dict[str, Any]:
        return {
            "group_0": {
                "format": group_format,
                "targets": copy.deepcopy(targets),
                "weights": copy.deepcopy(weights),
                "input_activations": copy.deepcopy(input_activations),
                "output_activations": copy.deepcopy(output_activations),
            }
        }

    @staticmethod
    def _qdtype_to_ct_num_bits_and_type(dtype: QDType) -> tuple[int, str]:
        """QDType → compressed-tensors QuantizationArgs 的 num_bits 与 type（int/float），权重/激活共用。"""
        if dtype == QDType.INT8:
            return 8, "int"
        if dtype == QDType.INT4:
            return 4, "int"
        if dtype == QDType.FLOAT:
            return 16, "float"
        if dtype == QDType.FP8_E4M3:
            return 8, "float"
        if dtype in (QDType.MXFP8, QDType.MXFP4):
            return 8, "float"
        if dtype == QDType.PLACEHOLDER:
            raise ValueError("QDType.PLACEHOLDER cannot be exported to compressed-tensors")
        raise ValueError(f"Unsupported QDType for compressed-tensors: {dtype}")

    @staticmethod
    def _qscope_to_ct_strategy(scope: QScope) -> str:
        """QScope → compressed-tensors strategy（与 QuantizationStrategy 字符串一致），权重/激活共用。"""
        mapping = {
            QScope.PER_TENSOR: "tensor",
            QScope.PER_CHANNEL: "channel",
            QScope.PER_GROUP: "group",
            QScope.PER_BLOCK: "block",
            QScope.PER_TOKEN: "token",
            QScope.PER_HEAD: "attn_head",
        }
        if scope not in mapping:
            raise ValueError(f"Unsupported QScope for compressed-tensors strategy: {scope}")
        return mapping[scope]

    def _build_default_weights(
        self,
        weight_q_scheme: QScheme,
        *,
        group_size: int | None = None,
        dynamic: bool = False,
    ) -> Dict[str, Any]:
        """
        由权重侧 QScheme 生成 config_groups 内 weights 字段。

        symmetric / strategy / num_bits / type 来自 scheme；权重落盘尺度多为标定得到，dynamic 恒为 False
        除非调用方显式传入（QScheme 本身不含 dynamic，与 compressed-tensors 中 weights 惯例一致）。
        """
        num_bits, type_str = self._qdtype_to_ct_num_bits_and_type(weight_q_scheme.dtype)
        strategy = self._qscope_to_ct_strategy(weight_q_scheme.scope)
        gs = group_size if weight_q_scheme.scope == QScope.PER_GROUP else None
        return {
            "num_bits": num_bits,
            "type": type_str,
            "symmetric": weight_q_scheme.symmetric,
            "strategy": strategy,
            "dynamic": dynamic,
            "group_size": gs,
            "actorder": None,
            "block_structure": None,
            "observer": "mse",
            "observer_kwargs": {},
        }

    def _build_default_input_activations(
        self,
        input_q_scheme: QScheme,
        *,
        group_size: int | None = None,
        dynamic: bool | None = None,
    ) -> Dict[str, Any]:
        """
        由激活侧 QScheme 生成 config_groups 内 input_activations 字段。

        QScheme 无 dynamic 字段；未显式传入时：``PER_TOKEN`` 视为运行时按 token 定标（dynamic=True），
        其余 scope 视为静态（dynamic=False），与常见 W8A8 静态/动态 IR 一致。
        """
        num_bits, type_str = self._qdtype_to_ct_num_bits_and_type(input_q_scheme.dtype)
        strategy = self._qscope_to_ct_strategy(input_q_scheme.scope)
        if dynamic is None:
            dynamic = input_q_scheme.scope == QScope.PER_TOKEN
        gs = group_size if input_q_scheme.scope == QScope.PER_GROUP else None
        return {
            "num_bits": num_bits,
            "type": type_str,
            "symmetric": input_q_scheme.symmetric,
            "strategy": strategy,
            "dynamic": dynamic,
            "group_size": gs,
            "actorder": None,
            "block_structure": None,
            "observer": None,
            "observer_kwargs": {},
        }

    def on_w8a8_static(self, prefix: str, module: qir.W8A8StaticFakeQuantLinear):
        self.update_config_group(
            group_format=self._CT_GROUP_FORMAT,
            targets=list(self._CT_TARGETS),
            weights=self._build_default_weights(module.weight_q_scheme),
            input_activations=self._build_default_input_activations(module.input_q_scheme),
            output_activations=None,
        )
        with torch.device(module.weight.device):
            weight = getattr(module, "weight")
            weight_scale = getattr(module, "weight_scale", None)
            weight_offset = getattr(module, "weight_offset", None)

            if weight_scale is None:
                raise ValueError(f"{prefix}: missing weight_scale for compressed-tensors export")

            self.write_tensor(prefix + ".weight", weight.to(torch.int8))
            self.write_tensor(prefix + ".weight_scale", weight_scale.to(torch.float32))
            if weight_offset is not None and torch.any(weight_offset != 0):
                self.write_tensor(
                    prefix + ".weight_zero_point",
                    self._normalize_channel_scale(weight_offset).to(torch.float32),
                )

            if getattr(module, "bias", None) is not None:
                self.write_tensor(prefix + ".bias", module.bias.to(torch.float32))

            input_scale = getattr(module, "input_scale", None)
            input_offset = getattr(module, "input_offset", None)
            if input_scale is not None:
                self.write_tensor(prefix + ".input_scale", input_scale.to(torch.float32))
            if input_offset is not None and torch.any(input_offset != 0):
                self.write_tensor(
                    prefix + ".input_zero_point",
                    input_offset.to(torch.float32),
                )

    def on_w8a8_dynamic_per_channel(self, prefix: str, module: qir.W8A8DynamicPerChannelFakeQuantLinear):
        self.update_config_group(
            group_format=self._CT_GROUP_FORMAT,
            targets=list(self._CT_TARGETS),
            weights=self._build_default_weights(module.weight_q_scheme),
            input_activations=self._build_default_input_activations(module.input_q_scheme),
            output_activations=None,
        )
        with torch.device(module.weight.device):
            weight = getattr(module, "weight")
            weight_scale = getattr(module, "weight_scale", None)
            weight_offset = getattr(module, "weight_offset", None)

            if weight_scale is None:
                raise ValueError(f"{prefix}: missing weight_scale for compressed-tensors export")

            self.write_tensor(prefix + ".weight", weight.to(torch.int8))
            self.write_tensor(prefix + ".weight_scale", weight_scale.to(torch.float32))
            if weight_offset is not None and torch.any(weight_offset != 0):
                self.write_tensor(
                    prefix + ".weight_zero_point",
                    self._normalize_channel_scale(weight_offset).to(torch.float32),
                )

            if getattr(module, "bias", None) is not None:
                self.write_tensor(prefix + ".bias", module.bias.to(torch.float32))

    def on_float_linear(self, prefix: str, module: nn.Linear):
        return self.on_float_module(prefix, module)

    def on_float_module(self, prefix: str, module: nn.Module):
        for name, param in module.named_parameters(recurse=False, prefix=prefix):
            self.write_tensor(name, param.detach().to(torch.float32))


CompressedTensorsConfig = CompressedTensorsQuantFormatConfig
CompressedTensorsSaver = CompressedTensorsQuantFormat

__all__ = [
    "CompressedTensorsQuantFormatConfig",
    "CompressedTensorsQuantFormat",
    "CompressedTensorsConfig",
    "CompressedTensorsSaver",
]
