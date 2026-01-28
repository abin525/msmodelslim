#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
上下文机制模块（最小可用实现）。

Context 以 dict 方式管理多个 namespace。
"""
from typing import Any, Dict, Iterable, Optional

import torch.multiprocessing as mp
from multiprocessing.managers import SyncManager
from dataclasses import dataclass

from msmodelslim.core.context.interface import IContextFactory, IContext


__all__ = [
    'Context',
    'SharedContext',
    'LocalContextFactory',
    'SharedContextFactory',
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

@dataclass
class SharedContextConfig:
    namespaces: Optional[Dict[str, SharedNamespace]] = None
    address: Optional[str] = None
    authkey: Optional[str] = None


class SharedContext(Context):
    """基于 torch.multiprocessing 的共享上下文。"""
    def __init__(
        self,
        config: SharedContextConfig,
        manager: Optional[mp.Manager] = None,
    ) -> None:
        self._manager = manager
        self._config = config
        self._namespaces = config.namespaces

    def create_namespace(self, key: str) -> Namespace:
        self._namespaces[key] = SharedNamespace(self._manager)
        return self._namespaces[key]

    def get_namespaces(self) -> Dict[str, SharedNamespace]:
        return self._namespaces
    
    def get_connection_info(self) -> tuple:
        """获取 Manager 的连接信息（address, authkey），用于子进程重连。
        
        Returns:
            tuple: (address, authkey) 元组，address 是地址字符串，authkey 是 bytes
        """
        return self._config

    def __repr__(self) -> str:
        return f"SharedContext(namespaces={list(self._namespaces.keys())})"


class LocalContextFactory(IContextFactory):
    """本地上下文工厂。
    
    用于创建单进程场景下的 Context 实例。
    """

    def create(self) -> Context:
        """创建本地 Context 实例。
        
        Returns:
            Context: 本地上下文实例
        """
        return Context()


class SharedContextFactory(IContextFactory):
    """共享上下文工厂。
    
    用于创建多进程场景下的 SharedContext 实例。
    支持两种模式：
    1. 主进程模式：创建新的 Manager 并初始化共享上下文
    2. 子进程模式：通过 address 和 authkey 连接到已有的 Manager
    """

    def __init__(
        self,
        manager: Optional[SyncManager] = None,
        address: Optional[str] = None,
        authkey: Optional[bytes] = None,
    ) -> None:
        """初始化共享上下文工厂。
        
        Args:
            manager: 已有的 Manager 实例（主进程模式，可选）
            address: Manager 的地址（子进程模式，用于重连）
            authkey: Manager 的认证密钥（子进程模式，用于重连）
        
        Raises:
            ValueError: address 和 authkey 必须同时提供或同时不提供
        """
        if (address is None) != (authkey is None):
            raise ValueError("address 和 authkey 必须同时提供或同时不提供")
        
        self._manager = manager
        self._address = address
        self._authkey = authkey

    def _get_or_create_manager(self) -> SyncManager:
        """获取或创建 Manager 实例。
        
        Returns:
            SyncManager: Manager 实例
        """
        if self._manager is not None:
            return self._manager
        
        if self._address is not None and self._authkey is not None:
            # 子进程模式：连接到已有的 Manager
            manager = SyncManager(address=self._address, authkey=self._authkey)
            manager.connect()
            return manager
        
        # 主进程模式：创建新的 Manager
        return mp.Manager()

    def _get_authkey(self, manager: SyncManager) -> bytes:
        """获取 Manager 的认证密钥。
        
        Args:
            manager: Manager 实例
            
        Returns:
            bytes: 认证密钥
        """
        # 注意：_authkey 是 Manager 的私有属性，这里提供一个封装方法
        # 以便在 API 变化时只需修改此处
        return manager._authkey

    def create(self) -> SharedContext:
        """创建共享 Context 实例。
        
        Returns:
            SharedContext: 共享上下文实例
        """
        manager = self._get_or_create_manager()
        
        config = SharedContextConfig(
            namespaces=manager.dict(),
            address=manager.address,
            authkey=self._get_authkey(manager),
        )
        
        return SharedContext(config=config, manager=manager)

    def create_from_config(self, config: SharedContextConfig) -> SharedContext:
        """从已有配置创建共享 Context 实例（用于子进程重连场景）。
        
        Args:
            config: 包含连接信息的配置对象
            
        Returns:
            SharedContext: 共享上下文实例
        """
        if config.address is None or config.authkey is None:
            raise ValueError("config 必须包含有效的 address 和 authkey")
        
        manager = SyncManager(address=config.address, authkey=config.authkey)
        manager.connect()
        
        return SharedContext(config=config, manager=manager)
