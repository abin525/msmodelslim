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
import os
import tempfile

import pytest

from msmodelslim.app.config_check.application import ConfigCheckApplication
from msmodelslim.core.practice.interface import PracticeConfig
from msmodelslim.utils.exception import SchemaValidateError


@pytest.fixture
def app():
    return ConfigCheckApplication()


def _write_yaml(content: str) -> str:
    """写入临时 YAML 文件并返回路径"""
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(content)
    return path


class TestCheckQuantConfig:
    """ConfigCheckApplication.check_quant_config 单元测试"""

    def test_valid_v0_config_passes(self, app):
        """modelslim_v0 正常配置文件校验通过"""
        path = _write_yaml(
            "apiversion: modelslim_v0\n"
            "spec:\n"
            "  calib_dataset: test.jsonl\n"
        )
        try:
            result = app.check_quant_config(path)
            assert result.passed is True
            assert result.errors == []
        finally:
            os.unlink(path)

    def test_unknown_apiversion_fails(self, app):
        """未知 apiversion 应返回校验失败"""
        path = _write_yaml(
            "apiversion: unknown_api\n"
            "spec: {}\n"
        )
        try:
            result = app.check_quant_config(path)
            assert result.passed is False
            assert len(result.errors) >= 1
            assert "unknown_api" in result.errors[0].message
        finally:
            os.unlink(path)

    def test_nonexistent_file_fails(self, app):
        """不存在的文件路径应返回校验失败"""
        result = app.check_quant_config("/nonexistent/path/config.yaml")
        assert result.passed is False
        assert len(result.errors) >= 1

    def test_v1_extra_field_fails(self, app):
        """modelslim_v1 spec 中的未知字段应被拒绝（extra='forbid'）"""
        path = _write_yaml(
            "apiversion: modelslim_v1\n"
            "spec:\n"
            "  dataset: test.jsonl\n"
            "  unknown_field: 123\n"
        )
        try:
            result = app.check_quant_config(path)
            assert result.passed is False
            assert any("unknown_field" in e.location or "Extra inputs" in e.message for e in result.errors)
        finally:
            os.unlink(path)


class TestPracticeConfigValidation:
    """PracticeConfig 直接校验测试（metadata/label/score）"""

    def test_valid_practice_config(self):
        """正常 PracticeConfig 校验通过"""
        config = PracticeConfig.model_validate({
            "apiversion": "modelslim_v0",
            "metadata": {
                "config_id": "test",
                "score": 90,
                "label": {"w_bit": 8, "a_bit": 8},
            },
            "spec": {},
        })
        assert config.metadata.score == 90

    def test_negative_score_fails(self):
        """score 为负值应抛出 SchemaValidateError"""
        with pytest.raises(SchemaValidateError) as exc_info:
            PracticeConfig.model_validate({
                "apiversion": "modelslim_v0",
                "metadata": {"config_id": "test", "score": -1},
                "spec": {},
            })
        assert "score" in str(exc_info.value)

    def test_label_extra_field_fails(self):
        """LabelConfig 中的未知字段应被拒绝（extra='forbid'）"""
        with pytest.raises(SchemaValidateError) as exc_info:
            PracticeConfig.model_validate({
                "apiversion": "modelslim_v0",
                "metadata": {
                    "config_id": "test",
                    "score": 90,
                    "label": {"w_bit": 8, "unknown_field": 123},
                },
                "spec": {},
            })
        assert "unknown_field" in str(exc_info.value)

    def test_w_bit_zero_fails(self):
        """w_bit=0 应抛出 SchemaValidateError（必须大于 0）"""
        with pytest.raises(SchemaValidateError):
            PracticeConfig.model_validate({
                "apiversion": "modelslim_v0",
                "metadata": {
                    "config_id": "test",
                    "score": 90,
                    "label": {"w_bit": 0},
                },
                "spec": {},
            })

    def test_multiple_errors_collected(self):
        """多个错误应一次性全部返回"""
        with pytest.raises(SchemaValidateError) as exc_info:
            PracticeConfig.model_validate({
                "apiversion": "modelslim_v0",
                "metadata": {
                    "config_id": "test",
                    "score": -1,
                    "label": {"w_bit": -1},
                },
                "spec": {},
            })
        error_str = str(exc_info.value)
        # 应同时包含 score 和 w_bit 的错误
        assert "score" in error_str
        assert "w_bit" in error_str
