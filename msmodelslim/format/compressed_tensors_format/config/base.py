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

Portions of this file (``QuantizationFormat``) are derived from
``compressed_tensors.config.base.CompressionFormat``
(https://github.com/neuralmagic/compressed-tensors).
Copyright (c) 2021-present Neuralmagic Inc. All Rights Reserved.
See the SPDX notice below and ``msmodelslim/Third_Party_Open_Source_Software_Notice``.
"""

# SPDX-FileCopyrightText: Copyright (c) 2021-present Neuralmagic Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The Apache-2.0 licensed portions above remain under Apache-2.0.
# Huawei modifications to this file are licensed under Mulan PSL v2.

from enum import Enum, unique

QUANTIZATION_CONFIG_NAME = "quantization_config"
SPARSITY_CONFIG_NAME = "sparsity_config"
TRANSFORM_CONFIG_NAME = "transform_config"
COMPRESSION_VERSION_NAME = "version"
QUANTIZATION_METHOD_NAME = "quant_method"
# Written to config.json ``version``; aligned with compressed-tensors schema.
DEFAULT_COMPRESSION_VERSION = "0.13.0"


@unique
class QuantizationFormat(str, Enum):
    dense = "dense"
    sparse_bitmask = "sparse-bitmask"
    sparse_24_bitmask = "sparse-24-bitmask"
    int_quantized = "int-quantized"
    float_quantized = "float-quantized"
    naive_quantized = "naive-quantized"
    pack_quantized = "pack-quantized"
    marlin_24 = "marlin-24"
    mixed_precision = "mixed-precision"
    nvfp4_pack_quantized = "nvfp4-pack-quantized"
    mxfp4_pack_quantized = "mxfp4-pack-quantized"
    mxfp8_quantized = "mxfp8-quantized"


__all__ = [
    "QuantizationFormat",
    "QUANTIZATION_CONFIG_NAME",
    "SPARSITY_CONFIG_NAME",
    "TRANSFORM_CONFIG_NAME",
    "COMPRESSION_VERSION_NAME",
    "QUANTIZATION_METHOD_NAME",
    "DEFAULT_COMPRESSION_VERSION",
]
