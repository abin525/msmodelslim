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
import torch
from abc import ABC, abstractmethod
from typing import Any, Iterable
from collections.abc import MutableMapping


class IValidatedDict(MutableMapping):
    """Abstract interface for validated dictionary.
    
    Validated dictionary is a dictionary that validates the values of the keys before setting them.
    Only python basic types and cpu torch.Tensor are allowed.
    Max depth is 10. If the depth is greater than 10, a SchemaValidateError will be raised.
    If the value is a torch.Tensor, it must be on cpu. If not, a SchemaValidateError will be raised.
    """
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __getitem__(self, key):
        pass

    def __setitem__(self, key, value) -> None:
       pass

    def __delitem__(self, key) -> None:
        pass

    def __iter__(self):
        pass

    def __len__(self) -> int:
        pass

    def __contains__(self, key) -> bool:
        pass

    def get(self, key, default=None):
        pass

    def keys(self):
        pass

    def values(self):
        pass

    def items(self):
        pass

    def update(self, *args, **kwargs) -> None:
        pass

    def setdefault(self, key, default=None):
        pass

    def pop(self, key, *args):
        pass

    def clear(self) -> None:
        pass

    def __repr__(self) -> str:
        pass


class INamespace(ABC):
    """Abstract interface for namespace.
    
    Namespace provides organized storage with two predefined sections:
    - state: For storing configuration and state data
    - debug: For storing debug and diagnostic information
    """

    @property
    @abstractmethod
    def state(self) -> IValidatedDict:
        """Get the state dictionary.
        
        Returns:
            Dict-like object for storing state data.
        """

    @property
    @abstractmethod
    def debug(self) -> IValidatedDict:
        """Get the debug dictionary.
        
        Returns:
            Dict-like object for storing debug/diagnostic data.
        """

    @abstractmethod
    def __repr__(self) -> str:
        """Return string representation."""


class IContext(ABC):
    """Abstract interface for context (manages multiple namespaces)."""

    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any:
        """Get a namespace by key."""

    @abstractmethod
    def create_namespace(self, key: str) -> INamespace:
        """Create a new namespace."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete a namespace by key."""

    @abstractmethod
    def keys(self) -> Iterable[str]:
        """List all namespace keys."""

    @abstractmethod
    def __getitem__(self, key: str) -> INamespace:
        """Get a namespace by key."""

    @abstractmethod
    def __delitem__(self, key: str) -> None:
        """Delete a namespace by key."""

    @abstractmethod
    def __contains__(self, key: str) -> bool:
        """Check if a namespace exists."""

    @abstractmethod
    def __iter__(self):
        """Iterate over namespace keys."""

    @abstractmethod
    def __len__(self) -> int:
        """Get the number of namespaces."""


class IContextFactory(ABC):
    """Abstract interface for context factory."""

    @abstractmethod
    def create(self, is_distributed: bool = False) -> IContext:
        """Create an IContext instance."""


