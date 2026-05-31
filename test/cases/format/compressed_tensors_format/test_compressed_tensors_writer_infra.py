#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Unit tests for msmodelslim.format.compressed_tensors_format.compressed_tensors_writer_infra."""

from __future__ import annotations

import pytest
import torch

from msmodelslim.format.compressed_tensors_format.compressed_tensors_writer_infra import (
    CompressedTensorSafetensorsWriterCreatorInfra,
    CompressedTensorSafetensorsWriterInfra,
)


class ConcreteWriter(CompressedTensorSafetensorsWriterInfra):
    def __init__(self) -> None:
        self.storage = {}

    def write(self, key: str, value: torch.Tensor) -> None:
        self.storage[key] = value

    def close(self) -> None:
        self.storage.clear()


class ConcreteWriterCreator(CompressedTensorSafetensorsWriterCreatorInfra):
    def create_safetensors_writer(self, part_file_size: int, save_directory: str, save_prefix: str):
        return ConcreteWriter()


class TestCompressedTensorSafetensorsWriterInfra:
    """Tests for CompressedTensorSafetensorsWriterInfra abstract interface."""

    def test_writer_infra_raise_type_error_when_instantiated_directly(self):
        with pytest.raises(TypeError):
            CompressedTensorSafetensorsWriterInfra()

    def test_concrete_writer_write_tensor_when_implemented(self):
        writer = ConcreteWriter()
        tensor = torch.tensor([1, 2, 3])

        writer.write("key", tensor)

        assert writer.storage["key"] is tensor


class TestCompressedTensorSafetensorsWriterCreatorInfra:
    """Tests for CompressedTensorSafetensorsWriterCreatorInfra abstract interface."""

    def test_creator_infra_raise_type_error_when_instantiated_directly(self):
        with pytest.raises(TypeError):
            CompressedTensorSafetensorsWriterCreatorInfra()

    def test_concrete_creator_return_writer_when_create_called(self):
        creator = ConcreteWriterCreator()

        writer = creator.create_safetensors_writer(4, "/tmp/save", "model")

        assert isinstance(writer, ConcreteWriter)
