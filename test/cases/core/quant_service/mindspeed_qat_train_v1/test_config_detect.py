#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from pathlib import Path

from msmodelslim.core.quant_service.mindspeed_qat_train_v1.config_detect import is_mindspeed_qat_train_v1_config


class TestIsMindSpeedQATTrainConfig:
    def test_return_true_when_apiversion_matches(self, tmp_path: Path):
        cfg = tmp_path / "train.yaml"
        cfg.write_text("apiversion: mindspeed_qat_train_v1\nspec: {}\n", encoding="utf-8")
        assert is_mindspeed_qat_train_v1_config(cfg) is True

    def test_return_false_when_apiversion_other(self, tmp_path: Path):
        cfg = tmp_path / "quant.yaml"
        cfg.write_text("apiversion: modelslim_v1\nspec: {}\n", encoding="utf-8")
        assert is_mindspeed_qat_train_v1_config(cfg) is False

