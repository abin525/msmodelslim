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

MindIE 量化落盘格式（协议骨架；完整逻辑见 core ``MindIEFormatSaver``）。
"""

from __future__ import annotations

# pylint: disable=duplicate-code

from typing import Any, Callable, Dict, Literal, Type

from torch import nn

from msmodelslim import logger
from msmodelslim.format.base import QuantFormatBase, QuantFormatConfig
from msmodelslim.format.interface import ExportContext

MINDIE_DESC_JSON_NAME = "quant_model_description.json"
MINDIE_SAFETENSORS_NAME = "quant_model_weight.safetensors"
_SAVE_PREFIX = MINDIE_SAFETENSORS_NAME.removesuffix(".safetensors")


class MindIEQuantFormatConfig(QuantFormatConfig):
    """与 core ``MindIEFormatConfig`` 字段对齐的格式配置。"""

    type: Literal["mindie_format_saver"] = "mindie_format_saver"
    part_file_size: int = 4


class MindIEQuantFormat(QuantFormatBase):
    """
    MindIE 导出格式，实现 :class:`~msmodelslim.format.interface.IFormat` 生命周期。

    当前为占位实现：打开/关闭 writer、构建 handler 映射；逐层写盘与描述 JSON
    待从 ``MindIEFormatSaver`` 迁移。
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
            self.json_writer = self._json_writer_infra.create_json_writer(save_directory, MINDIE_DESC_JSON_NAME)
        else:
            logger.warning("JSON writer infra not configured; MindIE description export skipped")

        if self._safetensors_writer_infra is not None:
            self.safetensors_writer = self._safetensors_writer_infra.create_safetensors_writer(
                part_file_size,
                save_directory,
                _SAVE_PREFIX,
            )
        else:
            logger.warning("Safetensors writer infra not configured; MindIE weight export skipped")

        self.processed_modules = set()
        self._module_handler_map = self.build_module_handler_map()
        logger.info(
            "Prepared MindIE export: save_directory=%s, part_file_size=%s",
            save_directory,
            part_file_size,
        )

    def support_distributed(self) -> bool:
        return True

    def build_module_handler_map(self) -> Dict[Type[nn.Module], Callable[[str, nn.Module], None]]:
        # TODO: register QIR / MindIE-specific handlers when migrating from MindIEFormatSaver
        return {}

    def finalize_export(self, model: nn.Module) -> None:
        super().finalize_export(model)
        # TODO: write quant_model_description.json from model / saver metadata
        logger.info("MindIE export finalized (stub): %s", self.config.save_directory)

    def merge_ranks(self) -> None:
        # TODO: merge per-rank shards (see core MindIEFormatSaver distributed path)
        logger.warning("MindIE merge_ranks is not implemented yet; skipping rank merge")


__all__ = [
    "MINDIE_DESC_JSON_NAME",
    "MINDIE_SAFETENSORS_NAME",
    "MindIEQuantFormatConfig",
    "MindIEQuantFormat",
]
