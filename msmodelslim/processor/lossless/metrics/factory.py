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

from typing import Dict, Iterable

from msmodelslim.utils.exception import SchemaValidateError

from .base import LosslessMetric, MetricSpec


class LosslessMetricRegistry:
    """Small explicit registry for built-in and third-party metrics."""

    _metrics: Dict[str, LosslessMetric] = {}

    @classmethod
    def register(cls, metric: LosslessMetric) -> LosslessMetric:
        name = getattr(metric, "name", None)
        if not isinstance(name, str) or not name:
            raise SchemaValidateError("Lossless metric must declare a non-empty name")
        if name in cls._metrics and cls._metrics[name].__class__ is not metric.__class__:
            raise SchemaValidateError(f"Lossless metric '{name}' is already registered")
        cls._metrics[name] = metric
        return metric

    @classmethod
    def resolve(cls, specs: Iterable[MetricSpec]):
        resolved = []
        for spec in specs:
            metric = cls._metrics.get(spec.name)
            if metric is None:
                raise SchemaValidateError(f"Unknown lossless metric: {spec.name}")
            metric.validate(spec)
            resolved.append((metric, spec))
        return tuple(resolved)

    @classmethod
    def names(cls):
        return tuple(sorted(cls._metrics))
