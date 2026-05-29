#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Type

import torch
from torch import nn

import msmodelslim.ir as qir
from msmodelslim import logger
from msmodelslim.format.base import QuantFormatBase, QuantFormatConfig
from msmodelslim.format.compressed_tensors_format.config.base import QUANTIZATION_CONFIG_NAME
from msmodelslim.format.compressed_tensors_format.quantization.quant_config import QuantizationConfig
from msmodelslim.format.interface import ExportContext
from msmodelslim.utils.security import (
    get_valid_read_path,
    get_valid_write_path,
    json_safe_dump,
    json_safe_load,
    safe_copy_file,
)

_HF_COPY_SUFFIXES = (".json", ".py", ".txt", ".jinja")
_HF_SKIP_SUFFIXES = ("index.json",)
_SAVE_PREFIX = "model"


class CompressedTensorsQuantFormatConfig(QuantFormatConfig):
    type: Literal["compressed_tensors"] = "compressed_tensors"
    part_file_size: int = 4


class CompressedTensorsQuantFormat(QuantFormatBase):
    """compressed-tensors 导出：层间写 safetensors，收尾从量化模型反向推导并写 ``config.json``。"""

    def __init__(
        self,
        config: QuantFormatConfig,
        ctx: ExportContext,
        json_writer_creator_infra: Any | None = None,
        safetensors_writer_creator_infra: Any | None = None,
    ) -> None:
        super().__init__(config, ctx, json_writer_creator_infra, safetensors_writer_creator_infra)
        self._safetensors_writer_creator_infra = safetensors_writer_creator_infra

    def prepare_export(self) -> None:
        if self._safetensors_writer_creator_infra is None:
            logger.warning(
                "Safetensors writer infra is not configured; compressed-tensors weight export is skipped."
            )
            return

        part_file_size = int(getattr(self.config, "part_file_size", 4))
        save_directory = str(self.ctx.save_directory)
        logger.info(
            "Preparing compressed-tensors export: save_directory=%s, part_file_size=%s, prefix=%s",
            save_directory,
            part_file_size,
            _SAVE_PREFIX,
        )
        self.safetensors_writer = self._safetensors_writer_creator_infra.create_safetensors_writer(
            part_file_size,
            save_directory,
            _SAVE_PREFIX,
        )

    def support_distributed(self) -> bool:
        return False

    def build_module_handler_map(self) -> Dict[Type[nn.Module], Callable[[str, nn.Module], None]]:
        return {
            qir.W8A8StaticFakeQuantLinear: self.on_w8a8_static,
            qir.W8A8DynamicPerChannelFakeQuantLinear: self.on_w8a8_dynamic_per_channel,
            nn.Linear: self.on_float_linear,
            nn.Module: self.on_float_module,
        }

    def process_module_tensors(self, prefix: str, module: nn.Module) -> None:
        # named_modules(memo=processed_modules) 会在 yield 前写入 memo，导致 float 模块被误判为已处理。
        super().process_module_tensors(prefix, module)

    def finalize_export(self, model: nn.Module) -> None:
        if self.ctx.source_model_path is not None:
            self._copy_hf_files(str(self.ctx.source_model_path), str(self.ctx.save_directory))
        self._update_config_json(model)
        super().finalize_export(model)
        logger.info("Compressed-tensors export completed: %s", self.config.save_directory)

    def on_w8a8_static(self, prefix: str, module: qir.W8A8StaticFakeQuantLinear) -> None:
        with torch.device(module.weight.device):
            weight = getattr(module, "weight")
            weight_scale = getattr(module, "weight_scale", None)
            weight_offset = getattr(module, "weight_offset", None)
            if weight_scale is None:
                raise ValueError(f"{prefix}: missing weight_scale for compressed-tensors export")

            self.safetensors_writer.write(prefix + ".weight", weight.to(torch.int8))
            self.safetensors_writer.write(prefix + ".weight_scale", weight_scale.unsqueeze(1))
            if weight_offset is not None and torch.any(weight_offset != 0):
                self.safetensors_writer.write(
                    prefix + ".weight_zero_point",
                    weight_offset.unsqueeze(-1),
                )

            if getattr(module, "bias", None) is not None:
                self.safetensors_writer.write(prefix + ".bias", module.bias)

            input_scale = getattr(module, "input_scale", None)
            input_offset = getattr(module, "input_offset", None)
            if input_scale is not None:
                self.safetensors_writer.write(prefix + ".input_scale", input_scale.to(torch.float32))
            if input_offset is not None and torch.any(input_offset != 0):
                self.safetensors_writer.write(
                    prefix + ".input_zero_point",
                    input_offset,
                )

    def on_w8a8_dynamic_per_channel(self, prefix: str, module: qir.W8A8DynamicPerChannelFakeQuantLinear) -> None:
        with torch.device(module.weight.device):
            weight = getattr(module, "weight")
            weight_scale = getattr(module, "weight_scale", None)
            weight_offset = getattr(module, "weight_offset", None)
            if weight_scale is None:
                raise ValueError(f"{prefix}: missing weight_scale for compressed-tensors export")

            ws = weight_scale
            if ws.dim() == 1:
                ws = ws.unsqueeze(-1)

            self.safetensors_writer.write(prefix + ".weight", weight.to(torch.int8))
            self.safetensors_writer.write(prefix + ".weight_scale", ws)
            if weight_offset is not None and torch.any(weight_offset != 0):
                self.safetensors_writer.write(
                    prefix + ".weight_zero_point",
                    weight_offset,
                )

            if getattr(module, "bias", None) is not None:
                self.safetensors_writer.write(prefix + ".bias", module.bias)

    def on_float_linear(self, prefix: str, module: nn.Linear) -> None:
        logger.debug("Exporting float Linear layer (unquantized): %s", prefix)
        return self.on_float_module(prefix, module)

    def on_float_module(self, prefix: str, module: nn.Module) -> None:
        for name, param in module.named_parameters(recurse=False, prefix=prefix):
            self.safetensors_writer.write(name, param.detach())

    def _copy_hf_files(self, input_path: str, output_path: str) -> None:
        for file in os.listdir(input_path):
            if not any(file.endswith(suffix) for suffix in _HF_COPY_SUFFIXES):
                continue
            if any(file.endswith(suffix) for suffix in _HF_SKIP_SUFFIXES):
                continue
            ori_file = os.path.join(input_path, file)
            dest_file = os.path.join(output_path, file)
            safe_copy_file(src_path=ori_file, dest_path=dest_file)
            os.chmod(dest_file, int("600", 8))

    def _update_config_json(self, model: nn.Module) -> None:
        config_path = os.path.join(self.config.save_directory, "config.json")
        if not self._ensure_config_json_exists(config_path):
            raise ValueError(f"config.json not found under {self.config.save_directory}")

        config_path = get_valid_read_path(config_path)
        config_data = json_safe_load(config_path)
        if not isinstance(config_data, dict):
            raise ValueError("Invalid config.json content, expected dict")

        config_data[QUANTIZATION_CONFIG_NAME] = self._build_quantization_config(model)
        write_path = get_valid_write_path(config_path, extensions=[".json"])
        json_safe_dump(config_data, write_path, indent=2)
        logger.info("Updated compressed-tensors quantization_config in %s", write_path)

    def _ensure_config_json_exists(self, config_path: str) -> bool:
        if os.path.exists(config_path):
            return True

        if self.ctx.source_model_path is not None:
            src_config_path = Path(self.ctx.source_model_path) / "config.json"
            if src_config_path.is_file():
                safe_copy_file(src_path=str(src_config_path), dest_path=config_path)
        return os.path.exists(config_path)

    def _build_quantization_config(self, model: nn.Module) -> Dict[str, Any]:
        qconfig = QuantizationConfig.from_model(model)
        if qconfig is None:
            raise ValueError("No quantized QIR module found in model")
        return qconfig.to_quantization_config_dict()

    @staticmethod
    def _normalize_channel_scale(t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            return t.unsqueeze(-1)
        return t


__all__ = [
    "CompressedTensorsQuantFormatConfig",
    "CompressedTensorsQuantFormat",
]
