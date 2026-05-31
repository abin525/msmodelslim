#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Unit tests for msmodelslim.format.compressed_tensors_format.config.base."""

from __future__ import annotations

from msmodelslim.format.compressed_tensors_format.config.base import (
    COMPRESSION_VERSION_NAME,
    QUANTIZATION_CONFIG_NAME,
    QUANTIZATION_METHOD_NAME,
    SPARSITY_CONFIG_NAME,
    TRANSFORM_CONFIG_NAME,
    QuantizationFormat,
)


class TestQuantizationFormat:
    """Tests for QuantizationFormat enum."""

    def test_quantization_format_int_quantized_value_when_accessed(self):
        assert QuantizationFormat.int_quantized.value == "int-quantized"

    def test_quantization_format_mixed_precision_value_when_accessed(self):
        assert QuantizationFormat.mixed_precision.value == "mixed-precision"

    def test_quantization_format_members_are_unique_when_enumerated(self):
        values = [member.value for member in QuantizationFormat]
        assert len(values) == len(set(values))


class TestConfigConstants:
    """Tests for compressed-tensors config field name constants."""

    def test_config_constants_match_expected_names_when_imported(self):
        assert QUANTIZATION_CONFIG_NAME == "quantization_config"
        assert SPARSITY_CONFIG_NAME == "sparsity_config"
        assert TRANSFORM_CONFIG_NAME == "transform_config"
        assert COMPRESSION_VERSION_NAME == "version"
        assert QUANTIZATION_METHOD_NAME == "quant_method"
