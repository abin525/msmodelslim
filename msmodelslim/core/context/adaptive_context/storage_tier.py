#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

adaptive_context.storage_tier
=============================

三级存储后端抽象与实现：

- ``DeviceStorage``：片上内存（NPU HBM），仅存 ``torch.Tensor``，记账 ``tensor.nbytes``。
- ``MemoryStorage``：内存（CPU RAM），存 CPU ``torch.Tensor`` 与非张量数据，持有 Python 对象引用。
- ``DiskStorage``：硬盘，张量经 safetensors 落盘，非张量经 pickle 落盘，记账文件大小。

所有后端实现统一的 :class:`StorageTier` 接口，供 :class:`TieredCacheStore` 调度。
容量管理为软上限累加：仅统计 context 自身 ``put`` 进来的数据大小，不与模型权重抢占判断。
"""

import os
import pickle  # nosec B403 - 缓存非张量对象序列化/反序列化，数据为本组件自写入
import hashlib
import threading
from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple

import torch

from msmodelslim.utils.logging import get_logger

logger = get_logger("msmodelslim.core.context.adaptive_context")

_TENSOR_EXT = ".safetensors"
_NON_TENSOR_EXT = ".pkl"


def _is_torch_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor)


class StorageTier(ABC):
    """单级存储后端抽象。

    所有后端以字符串 ``key`` 为索引，提供 ``put/get/delete/contains/used`` 能力。
    容量上限 ``capacity_limit`` 为字节，``used()`` 为当前已用字节，``remaining()``
    为剩余字节（不低于 0）。

    Attributes:
        tier_name: 层标识，``"device"`` / ``"memory"`` / ``"disk"``。
        capacity_limit: 容量上限（字节）。
        supports_tensor: 是否可存张量。
        supports_non_tensor: 是否可存非张量。
    """

    tier_name: str = ""
    supports_tensor: bool = True
    supports_non_tensor: bool = True

    def __init__(self, tier_name: str, capacity_limit: int, root_dir: Optional[str] = None):
        self.tier_name = tier_name
        self.capacity_limit = int(capacity_limit)
        self.root_dir = root_dir
        self._lock = threading.Lock()

    @abstractmethod
    def put(self, key: str, value: Any) -> int:
        """存入数据，返回占用字节数。"""

    @abstractmethod
    def get(self, key: str) -> Any:
        """读取数据，不改变存储位置。键不存在时抛 ``KeyError``。"""

    @abstractmethod
    def delete(self, key: str) -> int:
        """删除数据，返回释放字节数。键不存在时抛 ``KeyError``。"""

    @abstractmethod
    def contains(self, key: str) -> bool:
        """键是否存在。"""

    @abstractmethod
    def used(self) -> int:
        """当前已用字节数。"""

    def remaining(self) -> int:
        return max(self.capacity_limit - self.used(), 0)

    def __contains__(self, key: str) -> bool:
        return self.contains(key)


class DeviceStorage(StorageTier):
    """片上内存后端，仅存 NPU ``torch.Tensor``。

    张量经 ``.to(device)`` 迁移至目标设备后以引用持有；记账 ``tensor.nbytes``。
    非张量数据写入将抛出 :class:`TypeError`。
    """

    supports_tensor = True
    supports_non_tensor = False

    def __init__(self, capacity_limit: int, device: str = "npu:0"):
        super().__init__("device", capacity_limit)
        self.device = device
        self._store: dict = {}
        self._sizes: dict = {}

    def put(self, key: str, value: Any) -> int:
        if not _is_torch_tensor(value):
            raise TypeError("DeviceStorage only accepts torch.Tensor, got %s." % type(value).__name__)
        tensor = value
        if str(tensor.device) != self.device:
            tensor = tensor.to(self.device)
        size = tensor.nbytes
        with self._lock:
            self._store[key] = tensor
            self._sizes[key] = size
        return size

    def get(self, key: str) -> torch.Tensor:
        with self._lock:
            if key not in self._store:
                raise KeyError(key)
            return self._store[key]

    def delete(self, key: str) -> int:
        with self._lock:
            if key not in self._store:
                raise KeyError(key)
            del self._store[key]
            return self._sizes.pop(key)

    def contains(self, key: str) -> bool:
        with self._lock:
            return key in self._store

    def used(self) -> int:
        with self._lock:
            return sum(self._sizes.values())


class MemoryStorage(StorageTier):
    """内存后端，存 CPU ``torch.Tensor`` 与非张量数据。

    持有 Python 对象引用。张量记账 ``tensor.nbytes``，非张量记账
    ``len(pickle.dumps(value))``。NPU 张量在 ``put`` 时自动 ``.cpu()``。
    """

    supports_tensor = True
    supports_non_tensor = True

    def __init__(self, capacity_limit: int):
        super().__init__("memory", capacity_limit)
        self._store: dict = {}
        self._sizes: dict = {}

    @staticmethod
    def _sizeof(value: Any) -> int:
        if _is_torch_tensor(value):
            return value.nbytes
        return len(pickle.dumps(value))

    def put(self, key: str, value: Any) -> int:
        if _is_torch_tensor(value) and value.device.type != "cpu":
            value = value.cpu()
        size = self._sizeof(value)
        with self._lock:
            self._store[key] = value
            self._sizes[key] = size
        return size

    def get(self, key: str) -> Any:
        with self._lock:
            if key not in self._store:
                raise KeyError(key)
            return self._store[key]

    def delete(self, key: str) -> int:
        with self._lock:
            if key not in self._store:
                raise KeyError(key)
            del self._store[key]
            return self._sizes.pop(key)

    def contains(self, key: str) -> bool:
        with self._lock:
            return key in self._store

    def used(self) -> int:
        with self._lock:
            return sum(self._sizes.values())


class DiskStorage(StorageTier):
    """硬盘后端。张量经 safetensors 落盘，非张量经 pickle 落盘。

    文件路径：``<root_dir>/<sha1(key)><ext>``。记账文件实际大小。
    """

    supports_tensor = True
    supports_non_tensor = True

    def __init__(self, capacity_limit: int, root_dir: str):
        super().__init__("disk", capacity_limit, root_dir=root_dir)
        os.makedirs(root_dir, exist_ok=True)
        self._sizes: dict = {}

    def _path(self, key: str, ext: str) -> str:
        digest = hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()
        return os.path.join(self.root_dir, digest + ext)

    def _key_path(self, key: str) -> Tuple[str, str]:
        return self._path(key, _TENSOR_EXT), self._path(key, _NON_TENSOR_EXT)

    def put(self, key: str, value: Any) -> int:
        tensor_path, pkl_path = self._key_path(key)
        if _is_torch_tensor(value):
            tensor = value.cpu() if value.device.type != "cpu" else value
            self._save_tensor(tensor_path, tensor)
            size = os.path.getsize(tensor_path)
        else:
            with open(pkl_path, "wb") as f:
                pickle.dump(value, f)
            size = os.path.getsize(pkl_path)
        with self._lock:
            self._sizes[key] = size
        return size

    def get(self, key: str) -> Any:
        tensor_path, pkl_path = self._key_path(key)
        with self._lock:
            existed_as_tensor = key in self._sizes and os.path.exists(tensor_path)
        if existed_as_tensor:
            return self._load_tensor(tensor_path)
        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                return pickle.load(f)  # nosec B301 - 仅反序列化本组件自写入的缓存对象
        raise KeyError(key)

    def delete(self, key: str) -> int:
        tensor_path, pkl_path = self._key_path(key)
        with self._lock:
            if key not in self._sizes:
                raise KeyError(key)
            size = self._sizes.pop(key)
        for path in (tensor_path, pkl_path):
            if os.path.exists(path):
                os.remove(path)
        return size

    def contains(self, key: str) -> bool:
        tensor_path, pkl_path = self._key_path(key)
        return os.path.exists(tensor_path) or os.path.exists(pkl_path)

    def used(self) -> int:
        with self._lock:
            return sum(self._sizes.values())

    @staticmethod
    def _save_tensor(path: str, tensor: torch.Tensor) -> None:
        from safetensors.torch import save_file

        save_file({"value": tensor.contiguous()}, path)

    @staticmethod
    def _load_tensor(path: str) -> torch.Tensor:
        from safetensors.torch import load_file

        return load_file(path)["value"]
