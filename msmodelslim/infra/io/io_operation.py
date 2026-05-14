#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from __future__ import annotations

import os
from typing import Any, Dict

from msmodelslim.format.io_operation_infra import IOOperationInfra
from msmodelslim.infra.io.json_writer import JsonWriter
from msmodelslim.infra.io.safetensors import BufferedSafetensorsWriter, SafetensorsWriter
from msmodelslim.utils.logging import get_logger


class DefaultIOOperation(IOOperationInfra):
    """Format 导出默认 I/O 读写实现。"""

    def get_json_writer(self, config: Any, adapter: Any, kwargs: Dict[str, Any]) -> JsonWriter:
        save_directory = getattr(config, "save_directory", ".")
        file_name = kwargs.get("json_file_name", "desc_act_scales.json")
        return JsonWriter(save_directory, file_name)

    def get_safetensors_writer(self, config: Any) -> SafetensorsWriter | BufferedSafetensorsWriter:
        save_directory = str(getattr(config, "save_directory", "."))
        part_file_size = getattr(config, "part_file_size", 4)
        if part_file_size is not None and float(part_file_size) > 0:
            return BufferedSafetensorsWriter(
                logger=get_logger(),
                max_gb_size=int(part_file_size),
                save_directory=save_directory,
                save_prefix="model",
            )
        return SafetensorsWriter(
            logger=get_logger(),
            file_path=os.path.join(save_directory, "model.safetensors"),
        )

