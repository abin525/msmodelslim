#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
上下文机制模块（最小可用实现）。

Context 以 dict 方式管理多个 namespace。
"""
from typing import Any, Dict, Iterable, Optional

import torch.multiprocessing as mp
from msmodelslim.core.context.interface import IContextFactory, IContext


__all__ = [
    'Context',
    'TorchSharedContext',
    'ContextFactory',
    'ContextManager',
    'Namespace',
    'get_current_context',
]


class Namespace:
    """命名空间（类似 dict）。"""

    def __init__(self, data: Optional[Dict[str, Any]] = None) -> None:
        self._data = {}
        self._data["state"] = {}
        self._data["debug"] = {}

    def get(self, key: str, default: Any = None) -> Any:
        """获取资源。"""
        try:
            return self._data.get(key, default)
        except Exception as exc:
            raise RuntimeError(
                "反序列化失败，请检查传参是否存在 device tensor（需先转为 CPU）。"
            ) from exc

    def set(self, key: str, value: Any) -> None:
        """设置资源。"""
        try:
            self._data[key] = value
        except Exception as exc:
            raise RuntimeError(
                "写入失败，请检查传参是否存在 device tensor（需先转为 CPU）。"
            ) from exc

    def keys(self) -> Iterable[str]:
        """列出资源名称。"""
        return self._data.keys()

    def delete(self, key: str) -> None:
        """删除资源。"""
        self._data.pop(key, None)

    def __getitem__(self, key: str) -> Any:
        try:
            return self._data[key]
        except Exception as exc:
            raise RuntimeError(
                "反序列化失败，请检查传参是否存在 device tensor（需先转为 CPU）。"
            ) from exc

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Namespace({self._data})"


class SharedNamespace(Namespace):
    """命名空间（类似 dict）。"""

    def __init__(self, manager) -> None:
        self._data: Dict[str, Any] = manager.dict()
        self._data["state"] = manager.dict()
        self._data["debug"] = manager.dict()

    def get(self, key: str, default: Any = None) -> Any:
        """获取资源。"""
        try:
            return self._data.get(key, default)
        except Exception as exc:
            raise RuntimeError(
                "反序列化失败，请检查传参是否存在 device tensor（需先转为 CPU）。"
            ) from exc

    def set(self, key: str, value: Any) -> None:
        """设置资源。"""
        try:
            self._data[key] = value
        except Exception as exc:
            raise RuntimeError(
                "写入失败，请检查传参是否存在 device tensor（需先转为 CPU）。"
            ) from exc

    def __getitem__(self, key: str) -> Any:
        try:
            return self._data[key]
        except Exception as exc:
            raise RuntimeError(
                "反序列化失败，请检查传参是否存在 device tensor（需先转为 CPU）。"
            ) from exc



class Context(IContext):
    """上下文（以 dict 方式管理 namespace）。"""

    def __init__(self) -> None:
        self._namespaces: Dict[str, Namespace] = {}

    def create_namespace(self, key: str) -> Namespace:
        self._namespaces[key] = Namespace()
        return self._namespaces[key]

    def get(self, key: str, default: Any = None) -> Any:
        """获取指定 namespace。"""
        return self._namespaces.get(key, default)

    def delete(self, key: str) -> None:
        """删除指定 namespace。"""
        self._namespaces.pop(key, None)

    def keys(self) -> Iterable[str]:
        """列出所有 namespace 名称。"""
        return self._namespaces.keys()

    def __getitem__(self, key: str) -> Any:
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


class TorchSharedContext(Context):
    """基于 torch.multiprocessing 的共享上下文。"""
    def __init__(
        self,
        namespaces: Optional[Dict[str, SharedNamespace]] = None,
    ) -> None:
        if namespaces is None:
            self._manager = mp.Manager()
            self._namespaces: Dict[str, SharedNamespace] = self._manager.dict()
        else:
            self._manager = namespaces._manager
            self._namespaces = namespaces

    def create_namespace(self, key: str) -> Namespace:
        self._namespaces[key] = SharedNamespace(self._manager)
        return self._namespaces[key]

    def get_namespaces(self) -> SharedNamespace:
        return self._namespaces

    def __repr__(self) -> str:
        return f"TorchSharedContext(namespaces={list(self._namespaces.keys())})"


class ContextFactory(IContextFactory):
    """上下文工厂。"""

    def create(
        self,
        is_distributed: bool = False,
        namespaces: Optional[Dict[str, SharedNamespace]] = None,
    ) -> IContext:
        """创建 Context 实例。"""
        if is_distributed:
            ctx = TorchSharedContext(namespaces=namespaces)
        else:
            ctx = Context()
        return ctx
