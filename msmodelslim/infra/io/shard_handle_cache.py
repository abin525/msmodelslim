#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Safetensors shard 级 handle 缓存（convert P0 IO 优化）。

同一 dependency / shard 组内多个 IR 任务共享已打开的 ``safe_open`` 句柄，
避免每个任务重复 ``open/mmap`` 同一 ``.safetensors`` 文件。
"""

from __future__ import annotations

import json
import struct
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

_CacheEntry = tuple[Any, threading.Lock]


class ShardHandleCache:
    """线程安全的 (shard_path, device) → open handle LRU 缓存，生命周期为一个 dependency group。"""

    def __init__(self, max_shards: int = 2) -> None:
        self._max = max(1, max_shards)
        self._entries: OrderedDict[tuple[str, str], _CacheEntry] = OrderedDict()
        self._guard = threading.Lock()
        self.opens = 0
        self.hits = 0

    def load_tensors(
        self,
        model_path: Path,
        inverse_weight_map: dict[str, list[str] | None],
        device: str = "cpu",
    ) -> dict[str, Any]:
        """与 ``CheckpointReader.load_tensors`` 相同语义，复用 shard handle。"""
        from safetensors import safe_open

        out: dict[str, Any] = {}
        for shard, names in inverse_weight_map.items():
            shard_path = Path(shard)
            if not shard_path.is_absolute():
                shard_path = model_path / shard
            abs_path = str(shard_path.resolve())
            cache_key = (abs_path, str(device))

            try:
                handle, handle_lock = self._get_or_open(
                    cache_key,
                    lambda path=abs_path: safe_open(path, framework="pt", device=device),
                )
                load_keys = names if names is not None else list(handle.keys())
                with handle_lock:
                    for key in load_keys:
                        out[key] = handle.get_tensor(key)
            except RuntimeError as exc:
                if not _is_mmap_memory_error(exc):
                    raise
                out.update(_load_safetensors_without_mmap(Path(abs_path), names, device=device))
        return out

    def _get_or_open(self, cache_key: tuple[str, str], opener: Callable[[], Any]) -> _CacheEntry:
        with self._guard:
            cached = self._entries.get(cache_key)
            if cached is not None:
                self._entries.move_to_end(cache_key)
                self.hits += 1
                return cached

        handle = opener()
        entry: _CacheEntry = (handle, threading.Lock())

        with self._guard:
            existing = self._entries.get(cache_key)
            if existing is not None:
                self._close_handle(handle)
                self._entries.move_to_end(cache_key)
                self.hits += 1
                return existing
            while len(self._entries) >= self._max:
                _, evicted = self._entries.popitem(last=False)
                self._close_handle(evicted[0])
            self._entries[cache_key] = entry
            self.opens += 1
            return entry

    @staticmethod
    def _close_handle(handle: Any) -> None:
        try:
            handle.__exit__(None, None, None)
        except Exception:  # nosec B110
            pass

    def clear(self) -> None:
        with self._guard:
            for handle, _ in self._entries.values():
                self._close_handle(handle)
            self._entries.clear()


def _is_mmap_memory_error(exc: RuntimeError) -> bool:
    msg = str(exc).lower()
    return "mmap" in msg and ("cannot allocate memory" in msg or "unable to mmap" in msg)


def _load_safetensors_without_mmap(
    shard_path: Path,
    names: list[str] | None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Read selected tensors by byte range when safetensors mmap cannot open a large shard."""
    import torch

    with shard_path.open("rb") as fh:
        header_size = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_size))
        tensor_names = names if names is not None else [k for k in header if k != "__metadata__"]
        base_offset = 8 + header_size
        out: dict[str, Any] = {}
        for name in tensor_names:
            meta = header.get(name)
            if meta is None:
                continue
            dtype = _torch_dtype(meta["dtype"])
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            fh.seek(base_offset + start)
            data = bytearray(fh.read(end - start))
            tensor = torch.frombuffer(data, dtype=dtype).reshape(shape).clone()
            if str(device) != "cpu":
                tensor = tensor.to(device)
            out[name] = tensor
        return out


def _torch_dtype(name: str) -> Any:
    import torch

    mapping = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }
    optional = {
        "U16": "uint16",
        "U32": "uint32",
        "U64": "uint64",
        "F8_E4M3": "float8_e4m3fn",
        "F8_E5M2": "float8_e5m2",
    }
    if name in mapping:
        return mapping[name]
    attr = optional.get(name)
    if attr and hasattr(torch, attr):
        return getattr(torch, attr)
    raise ValueError(f"Unsupported safetensors dtype for non-mmap load: {name}")
