#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

AscendV1 量化落盘格式（协议骨架；完整逻辑见 core ``AscendV1Saver``）。
"""

from __future__ import annotations

# pylint: disable=duplicate-code

from typing import Any, Callable, Dict, Literal, Type

from pydantic import Field
from torch import nn

from msmodelslim import logger
from msmodelslim.format.base import QuantFormatBase, QuantFormatConfig
from msmodelslim.format.interface import ExportContext

ASCENDV1_DESC_JSON_NAME = "quant_model_description.json"
ASCENDV1_SAFETENSORS_NAME = "quant_model_weights.safetensors"
_SAVE_PREFIX = ASCENDV1_SAFETENSORS_NAME.removesuffix(".safetensors")


class AscendV1QuantFormatConfig(QuantFormatConfig):
    """与 core ``AscendV1Config`` 字段对齐的格式配置。"""

    type: Literal["ascendv1_saver"] = "ascendv1_saver"
    part_file_size: int = 4
    ext: Dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)


class AscendV1QuantFormat(QuantFormatBase):
    """
    AscendV1 导出格式，实现 :class:`~msmodelslim.format.interface.IFormat` 生命周期。

    当前为占位实现：打开/关闭 writer、构建 handler 映射；逐层写盘与描述 JSON
    待从 ``AscendV1Saver`` 迁移。
    """

    def __init__(
            self,
            config: QuantFormatConfig,
            ctx: ExportContext,
            json_writer_infra: Any | None = None,
            safetensors_writer_infra: Any | None = None,
    ) -> None:
        super().__init__(config, ctx, json_writer_infra, safetensors_writer_infra)
        self.json_writer = None
        self.safetensors_writer = None

    def prepare_export(self) -> None:
        save_directory = str(self.ctx.save_directory)
        part_file_size = int(getattr(self.config, "part_file_size", 4))

        if self._json_writer_infra is not None:
            self.json_writer = self._json_writer_infra.create_json_writer(save_directory, ASCENDV1_DESC_JSON_NAME)
        else:
            logger.warning("JSON writer infra not configured; AscendV1 description export skipped")

        if self._safetensors_writer_infra is not None:
            self.safetensors_writer = self._safetensors_writer_infra.create_safetensors_writer(
                part_file_size,
                save_directory,
                _SAVE_PREFIX,
            )
        else:
            logger.warning("Safetensors writer infra not configured; AscendV1 weight export skipped")

        self.processed_modules = set()
        self._module_handler_map = self.build_module_handler_map()
        logger.info(
            "Prepared AscendV1 export: save_directory=%s, part_file_size=%s",
            save_directory,
            part_file_size,
        )

    def support_distributed(self) -> bool:
        return True

    def build_module_handler_map(self) -> Dict[Type[nn.Module], Callable[[str, nn.Module], None]]:
        # TODO: register QIR / AscendV1-specific handlers when migrating from AscendV1Saver
        return {nn.Module: self._on_module_stub}

    def _on_module_stub(self, prefix: str, module: nn.Module) -> None:
        """占位 handler；完整导出逻辑待迁移。"""
        logger.debug("AscendV1 export stub skipped module: %s (%s)", prefix, type(module).__name__)

    def finalize_export(self, model: nn.Module) -> None:
        super().finalize_export(model)
        # TODO: write quant_model_description.json from model / saver metadata
        logger.info("AscendV1 export finalized (stub): %s", self.config.save_directory)

    def merge_ranks(self) -> None:
        # TODO: merge per-rank shards (see core AscendV1DistributedSaver)
        logger.warning("AscendV1 merge_ranks is not implemented yet; skipping rank merge")


__all__ = [
    "ASCENDV1_DESC_JSON_NAME",
    "ASCENDV1_SAFETENSORS_NAME",
    "AscendV1QuantFormatConfig",
    "AscendV1QuantFormat",
]
