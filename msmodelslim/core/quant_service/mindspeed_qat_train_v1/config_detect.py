#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Detect whether a YAML is a mindspeed_qat_train_v1 config."""

from __future__ import annotations

from pathlib import Path

from msmodelslim.utils.security import yaml_safe_load

MINDSPEED_QAT_TRAIN_APIVERSION = "mindspeed_qat_train_v1"


def is_mindspeed_qat_train_v1_config(config_path: str | Path) -> bool:
    raw = yaml_safe_load(str(config_path))
    if not isinstance(raw, dict):
        return False
    return raw.get("apiversion") == MINDSPEED_QAT_TRAIN_APIVERSION

