#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2
-------------------------------------------------------------------------
"""

from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

from msmodelslim.cli.qat.__main__ import get_dataset_dir, main


class TestGetDatasetDir:
    """Test suite for get_dataset_dir — qat 模块数据集目录解析。"""

    def test_get_dataset_dir_returns_existing_path(self):
        """主路径：返回路径应存在。"""
        result = get_dataset_dir()

        assert isinstance(result, Path)
        assert result.exists()
        assert result.is_dir()
        assert "lab_calib" in str(result)


class TestQATMain:
    """Test suite for main(args) — qat 入口编排。"""

    def _make_args(self, **overrides):
        defaults = dict(
            model_type=None,
            model_path="/fake/model",
            save_path="/fake/save",
            device="npu:0,1",
            config_path="/fake/config.yaml",
            trust_remote_code=False,
        )
        defaults.update(overrides)
        return Namespace(**defaults)

    @patch("msmodelslim.cli.qat.__main__.QATApplication")
    @patch("msmodelslim.cli.qat.__main__.QuantServiceProxy")
    def test_main_invokes_qat_application_with_parsed_args(self, mock_qs_cls, mock_app_cls):
        """主路径：main 应构造 QATApplication 并调用 app.qat(args)。"""
        mock_qs_cls.return_value = MagicMock()
        mock_app_instance = MagicMock()
        mock_app_cls.return_value = mock_app_instance

        args = self._make_args()
        main(args)

        mock_app_instance.qat.assert_called_once()
        call_kwargs = mock_app_instance.qat.call_args.kwargs
        assert call_kwargs["model_type"] is None
        assert call_kwargs["model_path"] == "/fake/model"
        assert call_kwargs["save_path"] == "/fake/save"
        assert call_kwargs["config_path"] == "/fake/config.yaml"
        assert call_kwargs["device_type"].value == "npu"
        assert call_kwargs["device_index"] == [0, 1]

