from abc import ABC, abstractmethod
from typing import Any, Iterable, Optional


__all__ = [
    'INamespace',
    'IContext',
    'IContextFactory',
    'ContextManager',
    'get_current_context',
]


class INamespace(ABC):
    """Abstract interface for namespace (dict-like container)."""

    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any:
        """Get a resource by key."""

    @abstractmethod
    def set(self, key: str, value: Any) -> None:
        """Set a resource by key."""

    @abstractmethod
    def keys(self) -> Iterable[str]:
        """List all resource keys."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete a resource by key."""

    @abstractmethod
    def __getitem__(self, key: str) -> Any:
        """Get a resource by key."""

    @abstractmethod
    def __setitem__(self, key: str, value: Any) -> None:
        """Set a resource by key."""

    @abstractmethod
    def __delitem__(self, key: str) -> None:
        """Delete a resource by key."""

    @abstractmethod
    def __contains__(self, key: str) -> bool:
        """Check if a resource exists."""

    @abstractmethod
    def __iter__(self):
        """Iterate over resource keys."""

    @abstractmethod
    def __len__(self) -> int:
        """Get the number of resources."""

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
    def create(self) -> IContext:
        """Create an IContext instance."""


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
