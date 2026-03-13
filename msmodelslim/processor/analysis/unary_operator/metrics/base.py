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
"""

from abc import abstractmethod
from typing import Any, Dict

from msmodelslim.processor.analysis.methods_base import BaseMethodFactory, LayerAnalysisMethod


class UnaryAnalysisMethod(LayerAnalysisMethod):
    """Base class for unary analysis methods."""

    @abstractmethod
    def compute_score(self, layer_data: Dict[str, Any]) -> float:
        """Compute analysis score for a layer given collected data."""
        ...


def _get_unary_method_classes() -> Dict[str, type[UnaryAnalysisMethod]]:
    """Lazy import unary methods to avoid circular dependency."""
    from .quantile import QuantileAnalysisMethod
    from .std import StdAnalysisMethod
    from .kurtosis import KurtosisAnalysisMethod

    return {
        "quantile": QuantileAnalysisMethod,
        "std": StdAnalysisMethod,
        "kurtosis": KurtosisAnalysisMethod,
    }


UnaryAnalysisMethodFactory = BaseMethodFactory(loader=_get_unary_method_classes)


__all__ = [
    "UnaryAnalysisMethod",
    "UnaryAnalysisMethodFactory",
]
