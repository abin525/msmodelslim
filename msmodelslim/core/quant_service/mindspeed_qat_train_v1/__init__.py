#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""MindSpeed delegated QAT training quant service backend."""

__all__ = [
    "MindSpeedQATTrainQuantService",
    "MindSpeedQATTrainQuantServiceConfig",
    "MindSpeedQATTrainQuantConfig",
]

from .quant_config import MindSpeedQATTrainQuantConfig
from .quant_service import MindSpeedQATTrainQuantService, MindSpeedQATTrainQuantServiceConfig

