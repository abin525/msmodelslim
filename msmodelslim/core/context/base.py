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
from msmodelslim.utils.logging import get_logger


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
    """Namespace implementation for single-process scenarios.
    
    Provides `.state` and `.debug` attributes for organized data storage.
    
    Usage:
        ns = Namespace()
        ns.state["model_path"] = "/path/to/model"
        ns.debug["iteration"] = 42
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


class _ValidatedDictProxy:
    """Wrapper around manager.dict() to enforce validation on writes.
    
    Security features:
    - Type whitelist: Only allows safe types (basic types, dict, list, tuple, torch.Tensor)
    - Nesting depth limit: Maximum 10 levels to prevent stack overflow
    - Auto CPU conversion: Automatically moves device tensors to CPU with warning
    """
    
    # Whitelist of allowed basic types
    ALLOWED_BASIC_TYPES = (str, int, float, bool, bytes, type(None))
    # Maximum nesting depth for collections
    MAX_NESTING_DEPTH = 10
    
    def __init__(self, manager: SyncManager, key_prefix: str = ""):
        """Initialize validated dict proxy.
        
        Args:
            manager: Multiprocessing manager instance
            key_prefix: Prefix for error messages (e.g., "state", "debug")
        """
        self._dict = manager.dict()
        self._key_prefix = key_prefix
    
    def _validate_and_process_value(self, value: Any, current_depth: int = 0, key_path: str = "") -> Any:
        """Validate value against whitelist and process it for safe storage.
        
        Args:
            value: The value to validate and process
            current_depth: Current nesting depth (for recursion tracking)
            key_path: Path to current key (for error messages)
            
        Returns:
            Processed value (with tensors moved to CPU if needed)
            
        Raises:
            ValueError: If nesting depth exceeds limit
            TypeError: If value type is not in whitelist
        """
        # Check nesting depth
        if current_depth > self.MAX_NESTING_DEPTH:
            raise ValueError(
                f"Nesting depth exceeds maximum allowed ({self.MAX_NESTING_DEPTH}) at '{key_path}'. "
                "This prevents potential stack overflow and pickle bombs."
            )
        
        # Check if it's a basic allowed type
        if isinstance(value, self.ALLOWED_BASIC_TYPES):
            return value
        
        # Check if it's a torch.Tensor
        try:
            import torch
            if isinstance(value, torch.Tensor):
                # Check if tensor is on CPU
                if value.is_cuda or (hasattr(value, 'device') and value.device.type != 'cpu'):
                    get_logger().warning(
                        f"Tensor at '{key_path}' is on device '{value.device}'. "
                        f"Automatically moving to CPU for shared storage. "
                        f"Consider moving tensors to CPU before storing in shared namespace."
                    )
                    return value.cpu()
                return value
        except ImportError:
            # torch not available, skip tensor check
            pass
        
        # Check if it's a dict
        if isinstance(value, dict):
            processed_dict = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    raise TypeError(
                        f"Dictionary keys must be strings, got {type(k).__name__} at '{key_path}'. "
                        f"Only string keys are allowed in shared namespace."
                    )
                new_key_path = f"{key_path}.{k}" if key_path else k
                processed_dict[k] = self._validate_and_process_value(v, current_depth + 1, new_key_path)
            return processed_dict
        
        # Check if it's a list
        if isinstance(value, list):
            processed_list = []
            for idx, item in enumerate(value):
                new_key_path = f"{key_path}[{idx}]"
                processed_list.append(self._validate_and_process_value(item, current_depth + 1, new_key_path))
            return processed_list
        
        # Check if it's a tuple
        if isinstance(value, tuple):
            processed_items = []
            for idx, item in enumerate(value):
                new_key_path = f"{key_path}[{idx}]"
                processed_items.append(self._validate_and_process_value(item, current_depth + 1, new_key_path))
            return tuple(processed_items)
        
        # Type not in whitelist
        raise TypeError(
            f"Type '{type(value).__name__}' is not allowed in shared namespace at '{key_path}'. "
            f"Allowed types: {', '.join(t.__name__ for t in self.ALLOWED_BASIC_TYPES)}, "
            f"dict (string keys only), list, tuple, torch.Tensor (CPU only). "
            f"This restriction prevents pickle deserialization vulnerabilities."
        )
    
    def __setitem__(self, key: str, value: Any) -> None:
        """Validate and set value."""
        new_key_path = f"{self._key_prefix}.{key}" if self._key_prefix else key
        processed_value = self._validate_and_process_value(value, current_depth=0, key_path=new_key_path)
        self._dict[key] = processed_value
    
    def __getitem__(self, key: str) -> Any:
        """Get value by key."""
        return self._dict[key]
    
    def __contains__(self, key: str) -> bool:
        """Check if key exists."""
        return key in self._dict
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value with default."""
        return self._dict.get(key, default)
    
    def keys(self):
        """Return all keys."""
        return self._dict.keys()
    
    def values(self):
        """Return all values."""
        return self._dict.values()
    
    def items(self):
        """Return all items."""
        return self._dict.items()
    
    def __repr__(self) -> str:
        return f"{self._key_prefix or 'ValidatedDict'}({dict(self._dict)})"


class SharedNamespace(INamespace):
    """Shared namespace for multi-process scenarios.
    
    Provides `.state` and `.debug` attributes for organized data storage.
    All data is validated before storage for security.
    
    Security features:
    - Type whitelist: Only allows safe types (basic types, dict, list, tuple, torch.Tensor)
    - Nesting depth limit: Maximum 10 levels to prevent stack overflow
    - Auto CPU conversion: Automatically moves device tensors to CPU with warning
    
    Usage:
        ns = SharedNamespace(manager)
        ns.state["model_path"] = "/path/to/model"
        ns.debug["iteration"] = 42
    """

    def __init__(self, manager: SyncManager) -> None:
        """Initialize shared namespace with validated state and debug dicts.
        
        Args:
            manager: Multiprocessing SyncManager instance
        """
        self._state = _ValidatedDictProxy(manager, key_prefix="state")
        self._debug = _ValidatedDictProxy(manager, key_prefix="debug")

    @property
    def state(self) -> _ValidatedDictProxy:
        """Get the state dictionary with validation."""
        return self._state

    @property
    def debug(self) -> _ValidatedDictProxy:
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
        if key in self._namespaces:
            raise ValueError(f"Namespace '{key}' already exists")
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

    def __repr__(self) -> str:
        # for security, hide the authkey
        return f"SharedContextConfig(address={self.address!r}, authkey=<hidden>)"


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
        if key in self._namespaces:
            raise ValueError(f"Namespace '{key}' already exists")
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
