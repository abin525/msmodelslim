#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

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
from typing import Any, Dict, Iterable

from msmodelslim.core.context.base import BaseNamespace
from msmodelslim.core.context.interface import IContextFactory, IContext


class Namespace(BaseNamespace):
    def __init__(self) -> None:
        super().__init__()


class LocalDictContext(IContext):
    def __init__(self) -> None:
        self._namespaces: Dict[str, Namespace] = {}

    def create_namespace(self, key: str) -> Namespace:
        if key not in self._namespaces:
            self._namespaces[key] = Namespace()
        return self._namespaces[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._namespaces.get(key, default)

    def delete(self, key: str) -> None:
        self._namespaces.pop(key, None)

    def keys(self) -> Iterable[str]:
        return self._namespaces.keys()

    def __getitem__(self, key: str) -> Namespace:
        return self._namespaces[key]

    def __delitem__(self, key: str) -> None:
        del self._namespaces[key]

    def __contains__(self, key: str) -> bool:
        return key in self._namespaces

    def __iter__(self):
        return iter(self._namespaces)

    def __len__(self) -> int:
        return len(self._namespaces)

    def __repr__(self) -> str:
        return f"Context(namespaces={list(self._namespaces.keys())})"


class LocalContextFactory(IContextFactory):
    def create(self) -> LocalDictContext:
        return LocalDictContext()

