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
from unittest.mock import MagicMock

import pytest

from msmodelslim.core.quant_service.modelslim_v1.quant_service import ModelslimV1QuantService
from msmodelslim.core.quant_service.modelslim_v1.save import AscendV1Config, MindIEFormatConfig
from msmodelslim.format.base import QuantFormatConfig
from msmodelslim.processor.save.processor import QuantSaveProcessorConfig


class TestModelslimV1QuantService:
    """Tests for ModelslimV1QuantService._build_save_processor_config."""

    @pytest.fixture
    def service(self):
        return ModelslimV1QuantService(
            quant_service_config=MagicMock(),
            dataset_loader=MagicMock(),
            context_factory=MagicMock(),
        )

    def _format_mock(self, fmt_type: str):
        fmt = MagicMock()
        fmt.type = fmt_type
        fmt.model_dump.return_value = {"type": fmt_type, "part_file_size": 4}
        return fmt

    def test_build_save_processor_config_returns_ascendv1_when_type_ascendv1_saver(self, service):
        """场景：format type 为 ascendv1_saver。预期：返回 AscendV1Config 并设置 save_directory。"""
        save_path = Path("/tmp/save")
        proc = service._build_save_processor_config(self._format_mock("ascendv1_saver"), save_path)
        assert isinstance(proc, AscendV1Config)
        assert proc.save_directory == str(save_path)

    def test_build_save_processor_config_returns_mindie_when_type_mindie_format_saver(self, service):
        """场景：format type 为 mindie_format_saver。预期：返回 MindIEFormatConfig。"""
        out = Path("/out")
        proc = service._build_save_processor_config(self._format_mock("mindie_format_saver"), out)
        assert isinstance(proc, MindIEFormatConfig)
        assert Path(proc.save_directory) == out

    def test_build_save_processor_config_returns_quant_save_when_unknown_type(self, service):
        """场景：未知 format type。预期：回退为 QuantSaveProcessorConfig。"""
        fmt = QuantFormatConfig()
        fallback = Path("/fallback")
        proc = service._build_save_processor_config(fmt, fallback)
        assert isinstance(proc, QuantSaveProcessorConfig)
        assert proc.format is fmt
        assert Path(proc.save_directory) == fallback
