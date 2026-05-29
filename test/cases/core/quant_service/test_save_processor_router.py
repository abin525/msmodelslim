#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Unit tests for save_processor_router.
"""

from pathlib import Path

from msmodelslim.core.quant_service.modelslim_v1.save import AscendV1Config, MindIEFormatConfig
from msmodelslim.core.quant_service.save_processor_router import build_save_processor_config
from msmodelslim.format.ascendV1_format.ascendV1 import AscendV1QuantFormatConfig
from msmodelslim.processor.save.processor import QuantSaveProcessorConfig


def test_build_save_processor_config_ascendv1():
    format_cfg = AscendV1QuantFormatConfig(part_file_size=8)
    save_path = Path("/tmp/quant_out")

    proc = build_save_processor_config(format_cfg, save_path)

    assert isinstance(proc, AscendV1Config)
    assert proc.type == "ascendv1_saver"
    assert proc.part_file_size == 8
    assert proc.save_directory == str(save_path)


def test_build_save_processor_config_mindie_format():
    from msmodelslim.format.mindie_format.mindie import MindIEQuantFormatConfig

    format_cfg = MindIEQuantFormatConfig()
    save_path = Path("/tmp/mindie_out")

    proc = build_save_processor_config(format_cfg, save_path)

    assert isinstance(proc, MindIEFormatConfig)
    assert proc.save_directory == str(save_path)


def test_build_save_processor_config_unknown_type_fallback():
    from unittest.mock import Mock

    format_cfg = Mock()
    format_cfg.type = "unknown_saver"
    format_cfg.model_dump.return_value = {"type": "unknown_saver"}

    proc = build_save_processor_config(format_cfg, Path("/tmp/fallback"))

    assert isinstance(proc, QuantSaveProcessorConfig)
    assert proc.type == "saver"
    assert proc.format is format_cfg
    assert proc.save_directory == "/tmp/fallback"
