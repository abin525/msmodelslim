#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Context module (minimal viable implementation).

Context manages multiple namespaces in a dict-like manner.
"""
from typing import Any, Dict, Iterable, Optional

import torch.multiprocessing as mp
from multiprocessing.managers import SyncManager
from dataclasses import dataclass

from msmodelslim.core.context.interface import IContextFactory, IContext, INamespace


__all__ = [
    'Context',
    'SharedContext',
    'LocalContextFactory',
    'SharedContextFactory',
    'SharedContextConfig',
    'Namespace',
    'SharedNamespace',
]


class Namespace(INamespace):
    """Namespace implementation (dict-like container)."""

    def __init__(self) -> None:
        self._data: Dict[str, Any] = {}
        self._data["state"] = {}
        self._data["debug"] = {}

    def get(self, key: str, default: Any = None) -> Any:
        """Get a resource by key."""
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Set a resource by key."""
        self._data[key] = value

    def keys(self) -> Iterable[str]:
        """List all resource keys."""
        return self._data.keys()

    def delete(self, key: str) -> None:
        """Delete a resource by key."""
        self._data.pop(key, None)

    def __getitem__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError:
            raise KeyError(f"Key '{key}' not found in namespace")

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
    """Shared namespace for multi-process scenarios using manager.dict()."""

    def __init__(self, manager: SyncManager) -> None:
        # Do not call super().__init__() as we use manager.dict() instead of regular dict
        self._data: Dict[str, Any] = manager.dict()
        self._data["state"] = manager.dict()
        self._data["debug"] = manager.dict()

    def get(self, key: str, default: Any = None) -> Any:
        """Get a resource by key.
        
        Note: May raise RuntimeError if deserialization fails (e.g., device tensor not on CPU).
        """
        try:
            return self._data.get(key, default)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to deserialize value for key '{key}'. "
                "Ensure tensors are on CPU before storing in shared namespace."
            ) from exc

    def set(self, key: str, value: Any) -> None:
        """Set a resource by key.
        
        Note: May raise RuntimeError if serialization fails (e.g., device tensor not on CPU).
        """
        try:
            self._data[key] = value
        except Exception as exc:
            raise RuntimeError(
                f"Failed to serialize value for key '{key}'. "
                "Ensure tensors are on CPU before storing in shared namespace."
            ) from exc

    def __getitem__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError:
            raise KeyError(f"Key '{key}' not found in shared namespace")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to deserialize value for key '{key}'. "
                "Ensure tensors are on CPU before storing in shared namespace."
            ) from exc



class Context(IContext):
    """Context implementation (manages multiple namespaces in a dict-like manner)."""

    def __init__(self) -> None:
        self._namespaces: Dict[str, Namespace] = {}

    def create_namespace(self, key: str) -> Namespace:
        """Create a new namespace with the given key."""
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


@dataclass
class SharedContextConfig:
    """Configuration for SharedContext, used for multi-process reconnection."""
    namespaces: Optional[Dict[str, SharedNamespace]] = None
    address: Optional[str] = None
    authkey: Optional[bytes] = None


class SharedContext(Context):
    """Shared context for multi-process scenarios using torch.multiprocessing."""

    def __init__(
        self,
        config: SharedContextConfig,
        manager: Optional[SyncManager] = None,
    ) -> None:
        # Do not call super().__init__() as we use shared namespaces from config
        self._manager = manager
        self._config = config
        self._namespaces: Dict[str, SharedNamespace] = config.namespaces

    def create_namespace(self, key: str) -> SharedNamespace:
        """Create a new shared namespace with the given key."""
        self._namespaces[key] = SharedNamespace(self._manager)
        return self._namespaces[key]

    def get_namespaces(self) -> Dict[str, SharedNamespace]:
        """Get all namespaces."""
        return self._namespaces

    def get_connection_info(self) -> SharedContextConfig:
        """Get the connection info for child processes to reconnect.
        
        Returns:
            SharedContextConfig: Configuration containing address and authkey for reconnection.
        """
        return self._config

    def __getitem__(self, key: str) -> SharedNamespace:
        return self._namespaces[key]

    def __repr__(self) -> str:
        return f"SharedContext(namespaces={list(self._namespaces.keys())})"


class LocalContextFactory(IContextFactory):
    """Stateless factory for creating local (single-process) Context instances."""

    def create(self) -> Context:
        """Create a local Context instance.
        
        Returns:
            Context: A new local context instance.
        """
        return Context()


class SharedContextFactory(IContextFactory):
    """Stateless factory for creating SharedContext instances.
    
    This factory is stateless and provides two creation methods:
    - create(): For main process to create a new shared context.
    - create_from_config(): For child process to reconnect to existing shared context.
    
    Usage:
        # Main process: create new shared context
        ctx = SharedContextFactory().create()
        config = ctx.get_connection_info()
        
        # Child process: reconnect using config
        ctx = SharedContextFactory.create_from_config(config)
    """

    def create(self) -> SharedContext:
        """Create a new SharedContext with a new Manager.
        
        Use this in the main process to initialize a shared context.
        
        Returns:
            SharedContext: A new shared context instance.
        """
        manager = mp.Manager()
        config = SharedContextConfig(
            namespaces=manager.dict(),
            address=manager.address,
            authkey=manager._authkey,
        )
        return SharedContext(config=config, manager=manager)

    @staticmethod
    def create_from_config(config: SharedContextConfig) -> SharedContext:
        """Reconnect to an existing SharedContext using config.
        
        Use this in child processes to reconnect to the parent's shared context.
        This method is static as it requires no factory state.
        
        Note: This is implementation-specific and not part of IContextFactory interface,
        as it only applies to multi-process scenarios.
        
        Args:
            config: Configuration containing address and authkey for reconnection.
            
        Returns:
            SharedContext: A shared context connected to the existing Manager.
            
        Raises:
            ValueError: If config is missing address or authkey.
        """
        if config.address is None or config.authkey is None:
            raise ValueError("config must contain valid address and authkey")
        
        manager = SyncManager(address=config.address, authkey=config.authkey)
        manager.connect()
        
        return SharedContext(config=config, manager=manager)
