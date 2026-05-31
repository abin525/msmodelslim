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

Shared fixtures for compressed_tensors_format unit tests.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from test.cases.format.compressed_tensors_format.stubs import install_compressed_tensors_stubs
from testing_utils.mock import mock_init_config, mock_kia_library, mock_security_library

mock_init_config()
mock_kia_library()
mock_security_library()

_path_mock = sys.modules["msmodelslim.utils.security.path"]
_path_mock.safe_copy_file = lambda src_path, dest_path, **kwargs: shutil.copy2(
    src_path, dest_path, follow_symlinks=False
)


class _NoopSafeWriteUmask:
    def __init__(self, umask=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


_path_mock.SafeWriteUmask = _NoopSafeWriteUmask

install_compressed_tensors_stubs()


@pytest.fixture
def temp_dir() -> str:
    return tempfile.mkdtemp()


@pytest.fixture
def export_ctx(temp_dir: str):
    from msmodelslim.format.interface import ExportContext

    return ExportContext(save_directory=Path(temp_dir))


@pytest.fixture
def writer_infra():
    from test.cases.format.compressed_tensors_format.helpers import MockSafetensorsWriterCreatorInfra

    return MockSafetensorsWriterCreatorInfra()


@pytest.fixture
def quant_format(export_ctx, writer_infra):
    from msmodelslim.format.compressed_tensors_format.compressed_tensors import (
        CompressedTensorsQuantFormat,
        CompressedTensorsQuantFormatConfig,
    )

    config = CompressedTensorsQuantFormatConfig(save_directory=str(export_ctx.save_directory))
    fmt = CompressedTensorsQuantFormat(
        config=config,
        ctx=export_ctx,
        safetensors_writer_creator_infra=writer_infra,
    )
    fmt.prepare_export()
    return fmt
