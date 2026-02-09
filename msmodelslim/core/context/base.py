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
from typing import Any, Dict, Iterable, Optional
from collections.abc import MutableMapping

import torch.multiprocessing as mp
# from multiprocessing.managers import SyncManager
from dataclasses import dataclass

from msmodelslim.core.context.interface import IContextFactory, IContext, INamespace

from msmodelslim.utils.logging import get_logger
from .peercred_manager import PeercredManager, PeercredSharedDict


class Namespace(INamespace):
    """Namespace implementation for single-process scenarios.
    
    Provides `.state` and `.debug` attributes for organized data storage.
    """

    def __init__(self) -> None:
        """Initialize namespace with state and debug dicts."""
        self._state: Dict[str, Any] = {}
        self._debug: Dict[str, Any] = {}

    @property
    def state(self) -> Dict[str, Any]:
        """Get the state dictionary."""
        return self._state

    @property
    def debug(self) -> Dict[str, Any]:
        """Get the debug dictionary."""
        return self._debug

    def __repr__(self) -> str:
        return f"Namespace(state={self._state}, debug={self._debug})"


class SharedNamespace(INamespace):
    """Shared namespace for multi-process scenarios.
    """

    def __init__(self, manager: PeercredManager) -> None:
        self._state = manager.dict()
        self._debug = manager.dict()

    @property
    def state(self) -> PeercredSharedDict:
        """Get the state dictionary with validation."""
        return self._state

    @property
    def debug(self) -> PeercredSharedDict:
        """Get the debug dictionary with validation."""
        return self._debug
    
    def __repr__(self) -> str:
        return f"SharedNamespace(state={dict(self._state._dict)}, debug={dict(self._debug._dict)})"



class Context(IContext):
    """Context implementation (manages multiple namespaces in a dict-like manner)."""

    def __init__(self) -> None:
        self._namespaces: Dict[str, Namespace] = {}

    def create_namespace(self, key: str) -> Namespace:
        """Create a new namespace with the given key."""
        if key not in self._namespaces:
            self._namespaces[key] = Namespace()
        return self._namespaces[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Get a namespace by key."""
        return self._namespaces.get(key, default)

    def delete(self, key: str) -> None:
        """Delete a namespace by key."""
        self._namespaces.pop(key, None)

    def keys(self) -> Iterable[str]:
        """List all namespace keys."""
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


class SharedContext(Context):
    """Shared context for multi-process scenarios using torch.multiprocessing."""

    def __init__(self) -> None:
        # Do not call super().__init__() as we use shared namespaces from config
        self._manager = PeercredManager()
        self._manager.start()
        self._address = self._manager.address
        self._namespaces = self._manager.dict()

    def _ensure_manager(self) -> PeercredManager:
        """Lazy reconnect to manager when unpickled."""
        if self._manager is None:
            self._manager = PeercredManager(address=self._address)
        return self._manager

    def create_namespace(self, key: str) -> SharedNamespace:
        """Create a new shared namespace with the given key."""
        if key not in self._namespaces:
            manager = self._ensure_manager()
            self._namespaces[key] = SharedNamespace(manager)
        return self._namespaces[key]

    def get_namespaces(self) -> Dict[str, SharedNamespace]:
        """Get all namespaces."""
        return self._namespaces 

    def __getitem__(self, key: str) -> SharedNamespace:
        return self._namespaces[key]

    def __repr__(self) -> str:
        return f"SharedContext(namespaces={list(self._namespaces.keys())})"

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state['_manager'] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._manager = None


class LocalContextFactory(IContextFactory):
    def create(self) -> Context:
        return Context()


class SharedContextFactory(IContextFactory):

    def create(self) -> SharedContext:
        return SharedContext()
