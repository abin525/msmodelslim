#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Offline weight-transform kernels for ``processor.convert``.

Stateless tensor ops on checkpoint layouts (FP8 block, GPTQ int4, etc.).
Processors in the parent package import from here; no convert-framework coupling.
"""

from msmodelslim.processor.convert.kernels.fp8_block import WEIGHT_SCALE_INV_SUFFIX, weight_dequant
from msmodelslim.processor.convert.kernels.gptq_int4 import (
    correct_gptq_v1_qzeros,
    gptq_dequant_to_linear_weight,
    resolve_gptq_symmetric,
    unpack_cols,
    unpack_rows,
)

__all__ = [
    "WEIGHT_SCALE_INV_SUFFIX",
    "weight_dequant",
    "correct_gptq_v1_qzeros",
    "gptq_dequant_to_linear_weight",
    "resolve_gptq_symmetric",
    "unpack_cols",
    "unpack_rows",
]
