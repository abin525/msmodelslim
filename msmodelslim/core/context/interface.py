from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, Optional


class INamespace(ABC):
    """命名空间（类似 dict）。"""

    def get(self, key: str, default: Any = None) -> Any:
        """获取资源。"""

    def set(self, key: str, value: Any) -> None:
        """设置资源。"""

    def keys(self) -> Iterable[str]:
        """列出资源名称。"""

    def delete(self, key: str) -> None:
        """删除资源。"""

    def __getitem__(self, key: str) -> Any:
        """获取资源。"""

    def __setitem__(self, key: str, value: Any) -> None:
        """设置资源。"""

    def __delitem__(self, key: str) -> None:
        """删除资源。"""

    def __contains__(self, key: str) -> bool:
        """检查资源是否存在。"""

    def __iter__(self):
        """遍历资源。"""

    def __len__(self) -> int:
        """获取资源数量。"""

    def __repr__(self) -> str:
        """返回资源字符串表示。"""


class IContext(ABC):

    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any:
        """获取指定 namespace。"""

    @abstractmethod
    def create_namespace(self, key: str) -> Any:
        """创建指定 namespace。"""

    @abstractmethod
    def delete(self, key: str) -> None:
        """删除指定 namespace。"""

    @abstractmethod
    def keys(self) -> Iterable[str]:
        """列出所有 namespace 名称。"""

    @abstractmethod
    def __getitem__(self, key: str) -> Any:
        """获取指定 namespace。"""

    @abstractmethod
    def __delitem__(self, key: str) -> None:
        """删除指定 namespace。"""

    @abstractmethod
    def __contains__(self, key: str) -> bool:
        """检查指定 namespace 是否存在。"""

    @abstractmethod
    def __iter__(self):
        """遍历所有 namespace。"""

    @abstractmethod
    def __len__(self) -> int:
        """获取所有 namespace 数量。"""

class IContextFactory(ABC):
    """上下文工厂接口。"""

    @abstractmethod
    def create(
        self,
        is_distributed: bool = False,
        shared_namespaces: Optional[Dict[str, Any]] = None,
    ) -> IContext:
        """创建 IContext 实例。"""


class ContextManager:
    """上下文生命周期管理器。"""

    _current: Optional[IContext] = None

    def __init__(self, ctx: Optional[IContext] = None) -> None:
        self._context = ctx
        self._previous: Optional[IContext] = None

    def __enter__(self) -> IContext:
        """进入上下文，返回 Context。"""
        if self._context is None:
            raise RuntimeError("Context is required for ContextManager.")
        self._previous = ContextManager._current
        ContextManager._current = self._context
        return self._context

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """退出上下文。"""
        ContextManager._current = self._previous
        self._context = None
        self._previous = None

    @classmethod
    def get_current(cls) -> Optional[IContext]:
        """获取当前上下文。"""
        return cls._current


def get_current_context() -> Optional[IContext]:
    """获取当前上下文。"""
    return ContextManager.get_current()
