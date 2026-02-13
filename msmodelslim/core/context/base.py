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
from abc import ABC, abstractmethod
from typing import Any, Callable, Iterable, Optional
from collections.abc import Sequence
from collections.abc import MutableMapping
import torch
from msmodelslim.core.context.interface import IContext, INamespace, IValidatedDict
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.core.context.constants import NAMESPACE_VALUE_WHITELIST

def _is_torch_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor)


def _validate_namespace_value(
    value: Any,
    whitelist: Sequence[type] = NAMESPACE_VALUE_WHITELIST,
    path: str = "value",
    depth: int = 1,
    max_depth: int = 10,
) -> None:
    if depth > max_depth:
        raise SchemaValidateError(
            f"Unsupported nesting depth at {path}: {depth}. "
            f"Maximum allowed depth is {max_depth}."
        )
    if _is_torch_tensor(value):
        if value.device.type != "cpu":
            raise SchemaValidateError(
                f"Unsupported torch.Tensor device at {path}: {value.device.type}. "
                "Only cpu tensors are allowed."
            )
        return

    if isinstance(value, list):
        for idx, item in enumerate(value):
            _validate_namespace_value(item, whitelist, f"{path}[{idx}]", depth + 1, max_depth)
        return

    if isinstance(value, tuple):
        for idx, item in enumerate(value):
            _validate_namespace_value(item, whitelist, f"{path}[{idx}]", depth + 1, max_depth)
        return

    if isinstance(value, dict):
        for key, item in value.items():
            _validate_namespace_value(key, whitelist, f"{path}.key", depth + 1, max_depth)
            _validate_namespace_value(item, whitelist, f"{path}[{repr(key)}]", depth + 1, max_depth)
        return

    primitive_types = tuple(
        t for t in whitelist if t not in (list, tuple, dict)
    )
    if isinstance(value, primitive_types):
        return

    raise SchemaValidateError(
        f"Unsupported value type at {path}: {type(value)}. "
        "Only Python basic types and cpu torch.Tensor are allowed."
    )


class ValidatedDict(IValidatedDict):
    def __init__(self, *args, **kwargs) -> None:
        self._dict = {}
        if args or kwargs:
            self.update(*args, **kwargs)
        self.whitelist = NAMESPACE_VALUE_WHITELIST

    def __getitem__(self, key):
        return self._dict[key]

    def __setitem__(self, key, value) -> None:
        _validate_namespace_value(value, whitelist=self.whitelist)
        self._dict[key] = value

    def __delitem__(self, key) -> None:
        del self._dict[key]

    def __iter__(self):
        return iter(self._dict)

    def __len__(self) -> int:
        return len(self._dict)

    def __contains__(self, key) -> bool:
        return key in self._dict

    def get(self, key, default=None):
        return self._dict.get(key, default)

    def keys(self):
        return self._dict.keys()

    def values(self):
        return self._dict.values()

    def items(self):
        return self._dict.items()

    def update(self, *args, **kwargs) -> None:
        update_dict = dict(*args, **kwargs)
        for _, value in update_dict.items():
            _validate_namespace_value(value, whitelist=self.whitelist)
        self._dict.update(update_dict)

    def setdefault(self, key, default=None):
        _validate_namespace_value(default, whitelist=self.whitelist)
        return self._dict.setdefault(key, default)

    def pop(self, key, *args):
        return self._dict.pop(key, *args)

    def clear(self) -> None:
        self._dict.clear()

    def __repr__(self) -> str:
        return repr(self._dict)


class BaseNamespace(INamespace):
    def __init__(self, dict_factory: Optional[Callable[[], MutableMapping]] = None) -> None:
        if dict_factory is None:
            dict_factory = ValidatedDict
        self._state = dict_factory()
        self._debug = dict_factory()

    @property
    def state(self) -> MutableMapping:
        return self._state

    @property
    def debug(self) -> MutableMapping:
        return self._debug

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(state={self._state}, debug={self._debug})"


class BaseContext(IContext, ABC):
    """Base context implementation with common dict-based namespace operations."""

    @abstractmethod
    def create_namespace(self, key: str) -> INamespace:
        """Create a new namespace. Subclasses define namespace type and storage."""

    def get(self, key: str, default: Any = None) -> Any:
        return self._namespaces.get(key, default)

    def delete(self, key: str) -> None:
        self._namespaces.pop(key, None)

    def keys(self) -> Iterable[str]:
        return self._namespaces.keys()

    def __getitem__(self, key: str) -> INamespace:
        if key not in self._namespaces:
            self.create_namespace(key)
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
        return f"{self.__class__.__name__}(namespaces={list(self._namespaces.keys())})"


class ContextManager:
    """Context lifecycle manager (context manager pattern)."""

    _current: Optional[IContext] = None

    def __init__(self, ctx: Optional[IContext] = None) -> None:
        self._context = ctx
        self._previous: Optional[IContext] = None

    def __enter__(self) -> IContext:
        """Enter the context and return the Context instance."""
        if self._context is None:
            raise RuntimeError("Context is required for ContextManager.")
        self._previous = ContextManager._current
        ContextManager._current = self._context
        return self._context

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit the context."""
        ContextManager._current = self._previous
        self._context = None
        self._previous = None

    @classmethod
    def get_current(cls) -> Optional[IContext]:
        """Get the current context."""
        return cls._current


def get_current_context() -> Optional[IContext]:
    """Get the current context."""
    return ContextManager.get_current()
