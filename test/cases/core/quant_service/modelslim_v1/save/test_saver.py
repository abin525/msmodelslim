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

from msmodelslim.core.quant_service.modelslim_v1.save.ascendv1 import AscendV1Config
from msmodelslim.core.quant_service.modelslim_v1.save.saver import AutoSaverBaseConfig


class TestAutoSaverBaseConfig:
    """Tests for AutoSaverBaseConfig via AscendV1Config."""

    def test_set_save_directory_updates_path_when_called(self):
        """场景：AscendV1Config.set_save_directory。预期：save_directory 更新为给定路径。"""
        cfg = AscendV1Config()
        assert isinstance(cfg, AutoSaverBaseConfig)
        assert cfg.save_directory == "."
        cfg.set_save_directory("/data/quant_out")
        assert cfg.save_directory == "/data/quant_out"
