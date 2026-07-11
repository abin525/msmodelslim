#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Quantization strategy schema for trainable linear quant."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field

from msmodelslim.core.quantizer.linear import LinearQConfig


class QuantStrategyConfig(BaseModel):
    qconfig: LinearQConfig = Field(description="量化配置")
    include: List[str] = Field(default_factory=lambda: ["*"], description="包含的模块名称")
    exclude: List[str] = Field(default_factory=list, description="排除的模块名称")


__all__ = ["QuantStrategyConfig"]
