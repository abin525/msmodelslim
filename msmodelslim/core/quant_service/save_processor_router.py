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
"""

from pathlib import Path
from typing import Dict, Optional, Type

from msmodelslim.core.quant_service.modelslim_v1.save import AscendV1Config, MindIEFormatConfig
from msmodelslim.format.base import QuantFormatConfig
from msmodelslim.processor.base import AutoProcessorConfig
from msmodelslim.processor.save.processor import QuantSaveProcessorConfig

# format type → runtime processor config class
SAVE_FORMAT_PROCESSOR_ROUTING: Dict[str, Type[AutoProcessorConfig]] = {
    "ascendv1_saver": AscendV1Config,
    "mindie_format_saver": MindIEFormatConfig,
}


def build_save_processor_config(
    format_cfg: QuantFormatConfig,
    save_path: Optional[Path] = None,
) -> AutoProcessorConfig:
    """Convert QuantFormatConfig to a registered AutoSessionProcessor config."""
    processor_cls = SAVE_FORMAT_PROCESSOR_ROUTING.get(format_cfg.type)
    if processor_cls is None:
        proc = QuantSaveProcessorConfig(type="saver", format=format_cfg)
        if save_path is not None:
            proc.set_save_directory(str(save_path))
        return proc

    proc = processor_cls.model_validate(format_cfg.model_dump(mode="python"))
    if save_path is not None:
        proc.set_save_directory(str(save_path))
    return proc
