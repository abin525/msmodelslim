#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Convert 专用轻量 ModelAdapter：仅持有 model_path，不加载模型代码与权重。
"""

from __future__ import annotations

from pathlib import Path

from msmodelslim.model.interface import IModel

MODELSLIM_CONVERT_APIVERSION = "modelslim_convert"
DEFAULT_CONVERT_MODEL_TYPE = "convert"


class ConvertPathModelAdapter(IModel):
    """modelslim_convert 使用的路径级适配器，实现 ``IModel`` 最小契约。"""

    def __init__(
        self,
        model_path: str | Path,
        model_type: str = DEFAULT_CONVERT_MODEL_TYPE,
        trust_remote_code: bool = False,
    ) -> None:
        self._model_path = Path(model_path)
        self._model_type = model_type
        self._trust_remote_code = trust_remote_code

    @property
    def model_type(self) -> str:
        return self._model_type

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def trust_remote_code(self) -> bool:
        return self._trust_remote_code
