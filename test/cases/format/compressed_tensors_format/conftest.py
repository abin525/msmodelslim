#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Shared fixtures for compressed_tensors_format unit tests."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from test.cases.format.compressed_tensors_format.stubs import install_compressed_tensors_stubs

install_compressed_tensors_stubs()

from msmodelslim.format.compressed_tensors_format.compressed_tensors import (
    CompressedTensorsQuantFormat,
    CompressedTensorsQuantFormatConfig,
)
from msmodelslim.format.interface import ExportContext
from test.cases.format.compressed_tensors_format.helpers import MockSafetensorsWriterCreatorInfra


@pytest.fixture(autouse=True)
def _bypass_export_path_security(monkeypatch):
    """Bypass path whitelist in export tests; focus on business logic."""
    import msmodelslim.format.compressed_tensors_format.compressed_tensors as ct_mod

    monkeypatch.setattr(ct_mod, "get_valid_read_path", lambda path, **kwargs: path)
    monkeypatch.setattr(ct_mod, "get_valid_write_path", lambda path, **kwargs: path)
    def _safe_copy(src_path, dest_path, **kwargs):
        shutil.copy2(src_path, dest_path)

    monkeypatch.setattr(ct_mod, "safe_copy_file", _safe_copy)

    def _json_load(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def _json_dump(data, path, **kwargs):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, **kwargs)

    monkeypatch.setattr(ct_mod, "json_safe_load", _json_load)
    monkeypatch.setattr(ct_mod, "json_safe_dump", _json_dump)


@pytest.fixture
def temp_dir() -> str:
    return tempfile.mkdtemp()


@pytest.fixture
def export_ctx(temp_dir: str) -> ExportContext:
    return ExportContext(save_directory=Path(temp_dir))


@pytest.fixture
def writer_infra() -> MockSafetensorsWriterCreatorInfra:
    return MockSafetensorsWriterCreatorInfra()


@pytest.fixture
def quant_format(export_ctx: ExportContext, writer_infra: MockSafetensorsWriterCreatorInfra):
    config = CompressedTensorsQuantFormatConfig(save_directory=str(export_ctx.save_directory))
    fmt = CompressedTensorsQuantFormat(
        config=config,
        ctx=export_ctx,
        safetensors_writer_creator_infra=writer_infra,
    )
    fmt.prepare_export()
    return fmt
