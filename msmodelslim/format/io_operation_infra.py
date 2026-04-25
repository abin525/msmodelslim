#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class IOOperationInfra(ABC):
    """I/O 操作抽象接口"""

    @abstractmethod
    def resolve_save_directory(self, config: Any, adapter: Any, kwargs: Dict[str, Any]) -> str:
        raise NotImplementedError

    @abstractmethod
    def get_json_writer(self, config: Any, adapter: Any, kwargs: Dict[str, Any]) -> object:
        raise NotImplementedError

    @abstractmethod
    def get_safetensors_writer(self, config: Any) -> object:
        raise NotImplementedError