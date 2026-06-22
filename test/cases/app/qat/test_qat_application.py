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

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from testing_utils.mock import mock_init_config

from msmodelslim.utils.exception import UnsupportedError

mock_init_config()


class TestQATApplication(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = Path(self.temp_dir) / "model"
        self.model_path.mkdir()
        self.save_path = Path(self.temp_dir) / "save"
        self.save_path.mkdir()

    def tearDown(self):
        if Path(self.temp_dir).exists():
            shutil.rmtree(self.temp_dir)

    def test_qat_accepts_mindspeed_qat_train_v1_config(self):
        from msmodelslim.app.qat import QATApplication

        config_file = Path(self.temp_dir) / "qat_train.yaml"
        config_file.write_text("apiversion: mindspeed_qat_train_v1\nspec: {}\n", encoding="utf-8")

        quant_service = MagicMock()
        app = QATApplication(quant_service=quant_service)
        app.qat(
            model_type=None,
            model_path=str(self.model_path),
            save_path=str(self.save_path),
            config_path=str(config_file),
            trust_remote_code=False,
        )

        quant_service.quantize.assert_called_once()
        call_kwargs = quant_service.quantize.call_args.kwargs
        assert call_kwargs["quant_config"].apiversion == "mindspeed_qat_train_v1"
        assert call_kwargs["model_adapter"].model_type == "mindspeed_qat_train"

    def test_qat_rejects_non_whitelisted_apiversion(self):
        from msmodelslim.app.qat import QATApplication

        config_file = Path(self.temp_dir) / "not_qat.yaml"
        config_file.write_text("apiversion: modelslim_v1\nspec: {}\n", encoding="utf-8")

        quant_service = MagicMock()
        app = QATApplication(quant_service=quant_service)
        with self.assertRaises(UnsupportedError):
            app.qat(
                model_type="Qwen3-4B",
                model_path=str(self.model_path),
                save_path=str(self.save_path),
                config_path=str(config_file),
            )


if __name__ == "__main__":
    unittest.main()

