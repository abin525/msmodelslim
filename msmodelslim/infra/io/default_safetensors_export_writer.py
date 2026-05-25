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
from __future__ import annotations

import os

from msmodelslim import logger
from msmodelslim.format.ascendV1_format import AscendV1TensorsWriterInfra
from msmodelslim.format.compressed_tensors_format import CompressedTensorsWriterInfra
from msmodelslim.format.mindie_format import MindIETensorsWriterInfra
from msmodelslim.infra.io.utils.safetensors import BufferedSafetensorsWriter, SafetensorsWriter


class DefaultSafetensorsExportWriter(
    AscendV1TensorsWriterInfra,
    MindIETensorsWriterInfra,
    CompressedTensorsWriterInfra,
):
    def get_safetensors_writer(self, part_file_size: int, save_directory: str,
                               save_prefix: str) -> SafetensorsWriter | BufferedSafetensorsWriter:
        if part_file_size is not None and float(part_file_size) > 0:
            return BufferedSafetensorsWriter(
                logger=logger,
                max_gb_size=int(part_file_size),
                save_directory=save_directory,
                save_prefix=save_prefix,
            )
        return SafetensorsWriter(
            logger=logger,
            file_path=os.path.join(save_directory, "model.safetensors"),
        )


__all__ = ["DefaultSafetensorsExportWriter"]
