#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Trainable linear quant processor (TLQ)."""

from .api import TrainableLinearQuantProcessorConfig
from .processor import TrainableLinearQuantProcessor

__all__ = [
    "TrainableLinearQuantProcessor",
    "TrainableLinearQuantProcessorConfig",
]
