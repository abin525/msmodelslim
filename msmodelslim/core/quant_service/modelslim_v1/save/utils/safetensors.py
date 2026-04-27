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
import os
import shutil
from typing import Dict, List

import torch
from safetensors.torch import save as serialize_to_bytes  # save(tensors) -> bytes (纯序列化, 无 I/O)
from safetensors.torch import save_file

from msmodelslim.utils.security import get_valid_write_path, SafeWriteUmask, get_write_directory, \
    json_safe_dump

ONE_GB_FILE_BYTES = 1073741824  # 1G, 1 * 1024 * 1024 * 1024
FILE_TMP_SUFFIX = '-of-00000.safetensors'


class _PendingWrite:
    """跟踪一个异步写入任务"""
    __slots__ = ('future', 'file_name', 'file_keys')

    def __init__(self, future, file_name, file_keys):
        self.future = future
        self.file_name = file_name
        self.file_keys = file_keys


def get_index_json(file_map_dict, total_size):
    index_json_dict = {
        'metadata': {'total_size': total_size},
        'weight_map': file_map_dict
    }
    return index_json_dict


class SafetensorsWriter:
    def __init__(self, logger, file_path):
        self.logger = logger
        file_path = get_valid_write_path(file_path, extensions=['safetensors'])
        self.file_path = file_path
        self.safetensors_weight = {}

    def write(self, key: str, value: torch.Tensor):
        self.safetensors_weight[key] = value.cpu().contiguous()

    def close(self):
        with SafeWriteUmask(umask=0o377):
            save_file(self.safetensors_weight, self.file_path)
        self.logger.info(f'Save safetensors to {self.file_path} successfully')


class BufferedSafetensorsWriter(SafetensorsWriter):

    def __init__(
            self,
            logger,
            max_gb_size: int = 4,
            save_directory: str = '.',
            save_prefix: str = "quant_model_weight"
    ):
        super().__init__(logger, save_prefix + '.safetensors')
        self.logger = logger
        self.saved_keys_map: Dict[str, str] = {}
        self.wait_save_keys: Dict[str, torch.Tensor] = {}
        self.max_size: int = max_gb_size * ONE_GB_FILE_BYTES
        self.save_prefix: str = save_prefix
        self.total_size: int = 0
        self._wait_save_size: int = 0
        self._save_count: int = 0
        self.save_directory: str = save_directory

    @property
    def save_directory(self) -> str:
        return self._save_directory

    @save_directory.setter
    def save_directory(self, value: str) -> None:
        self._save_directory = get_write_directory(value, write_mode=0o750)

    def save_index(self):
        # process safetensors index json
        if self._save_count <= 99999:
            suffix = f"-of-{self._save_count:05d}.safetensors"
        else:
            suffix = f"-of-{self._save_count}.safetensors"
        for key in self.saved_keys_map.keys():
            self.saved_keys_map[key] = self.saved_keys_map[key].replace(FILE_TMP_SUFFIX, suffix)

        # save index json
        index_json_dict = get_index_json(self.saved_keys_map, self.total_size)
        index_json_name = os.path.join(self.save_directory, self.save_prefix + '.safetensors.index.json')
        index_json_path = get_valid_write_path(index_json_name, extensions=[".json"])
        json_safe_dump(index_json_dict, index_json_path, indent=2)
        self.logger.debug(f'Save index json to {index_json_path} successfully')

    def _dedupe_shared_storage(self, keys_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Resolve shared storage: prefer embed_tokens, write other keys (e.g. lm_head.weight) as clones."""
        seen_ptr: Dict[int, str] = {}
        out: Dict[str, torch.Tensor] = {}
        for k in sorted(keys_dict.keys(), key=lambda x: (0 if "embed_tokens" in x else 1, x)):
            t = keys_dict[k]
            if not t.is_contiguous():
                t = t.contiguous()
            ptr = t.data_ptr()
            if ptr in seen_ptr:
                self.logger.warning(
                    "Saving %s as clone (shares storage with %s) so both keys exist for tie_word_embeddings.",
                    k, seen_ptr[ptr],
                )
                out[k] = t.clone()
                continue
            seen_ptr[ptr] = k
            out[k] = t
        return out

    def save_one_file(self) -> None:
        # no tensors no saving
        if not self.wait_save_keys:
            return

        # one tensor larger than max size
        if self._wait_save_size > self.max_size:
            self.logger.warning(f'Tensor is too large with size {self._wait_save_size / ONE_GB_FILE_BYTES}GB, '
                                f'exceeds file size limit: {self.max_size / ONE_GB_FILE_BYTES}GB')

        # Dedupe shared storage (e.g. tie_word_embeddings: lm_head.weight vs embed_tokens.weight)
        tensors_to_save = self._dedupe_shared_storage(self.wait_save_keys)

        self._save_count += 1
        save_file_name = f"{self.save_prefix}-{self._save_count:05d}{FILE_TMP_SUFFIX}"
        full_save_file_name = os.path.join(self.save_directory, save_file_name)
        full_save_file_name = get_valid_write_path(full_save_file_name, extensions=[".safetensors"])

        self.logger.debug(f"Start save {full_save_file_name}")
        with SafeWriteUmask(umask=0o377):
            save_file(tensors_to_save, full_save_file_name)
        self.saved_keys_map.update({key: save_file_name for key in self.wait_save_keys.keys()})
        self.wait_save_keys.clear()
        self._wait_save_size = 0
        self.logger.debug(f"End save {full_save_file_name}")

    def write(self, key: str, value: torch.Tensor) -> None:
        if value.device.type == 'meta':
            self.logger.warning(f"Skip meta tensor {key}")
            return

        tensor = value.detach().cpu().contiguous()

        tensor_size = tensor.numel() * tensor.element_size()
        if self._wait_save_size + tensor_size >= self.max_size:
            self.save_one_file()

        self.wait_save_keys[key] = tensor
        self.total_size += tensor_size
        self._wait_save_size += tensor_size

    def close(self) -> None:
        # save last file if needed
        self.save_one_file()

        # rename safetensors
        for i in range(self._save_count):
            src_file = os.path.join(self.save_directory, f"{self.save_prefix}-{i + 1:05d}{FILE_TMP_SUFFIX}")
            # 仿照开源权重命名均为model-0000x-of-0000x.safetensors，超过99999命名为model-x-of-x.safetensors
            if self._save_count <= 99999:
                dst_file_name = f"{self.save_prefix}-{i + 1:05d}-of-{self._save_count:05d}.safetensors"
            else:
                dst_file_name = f"{self.save_prefix}-{i + 1}-of-{self._save_count}.safetensors"
            dst_file = os.path.join(self.save_directory, dst_file_name)
            shutil.move(src_file, dst_file)
            self.logger.debug(f"{src_file} -> {dst_file}")
        self.logger.debug(f'Save .safetensors to {self.save_directory} successfully')

        self.save_index()
        self.logger.info(f'Save safetensors files to {self.save_directory} successfully')


class AsyncBufferedSafetensorsWriter(BufferedSafetensorsWriter):
    """异步分片 safetensors 写入器

    主线: serialize_to_bytes(tensors) → bytes (序列化, 接受 CPU 开销)
    后台线程: f.write(bytes) (纯 I/O, 释放 GIL, 不与主线程的 QuaRot/FlexSmooth 抢 GIL)

    同步版 save_one_file() 的 save_file() 阻塞主线程 18-27s (序列化 + I/O).
    异步版主线程只承担序列化(~3.5s), I/O(~19s) 丢给后台线程,
    主线程立即返回继续处理下一层量化, 实现 Compute-Save 重叠.

    用法: 替换 BufferedSafetensorsWriter, 通过 best_practice.yaml 配置:
      save:
      - type: ascendv1_saver
        part_file_size: 4
        async_io: true
    """

    def __init__(self, logger, max_gb_size: int = 4, save_directory: str = '.',
                 save_prefix: str = "quant_model_weight"):
        super().__init__(logger, max_gb_size, save_directory, save_prefix)
        from concurrent.futures import ThreadPoolExecutor
        self._io_executor = ThreadPoolExecutor(max_workers=1)
        self._pending_writes: List[_PendingWrite] = []

    def save_one_file(self) -> None:
        if not self.wait_save_keys:
            return

        if self._wait_save_size > self.max_size:
            self.logger.warning(f'Tensor is too large with size {self._wait_save_size / ONE_GB_FILE_BYTES}GB, '
                                f'exceeds file size limit: {self.max_size / ONE_GB_FILE_BYTES}GB')

        t_dedupe_start = __import__('time').time()
        tensors_to_save = self._dedupe_shared_storage(self.wait_save_keys)
        t_dedupe = (__import__('time').time() - t_dedupe_start) * 1000

        self._save_count += 1
        save_file_name = f"{self.save_prefix}-{self._save_count:05d}{FILE_TMP_SUFFIX}"
        full_save_file_name = os.path.join(self.save_directory, save_file_name)
        full_save_file_name = get_valid_write_path(full_save_file_name, extensions=[".safetensors"])

        file_keys = {key: save_file_name for key in self.wait_save_keys.keys()}
        self.saved_keys_map.update(file_keys)
        self.wait_save_keys.clear()
        self._wait_save_size = 0

        t_ser_start = __import__('time').time()
        data = serialize_to_bytes(tensors_to_save)
        t_ser = (__import__('time').time() - t_ser_start) * 1000

        self.logger.info(f"[Safetensors-save-async] Submit {save_file_name}, "
                         f"count={len(tensors_to_save)}, dedupe={t_dedupe:.1f}ms, "
                         f"ser={t_ser:.1f}ms, size={len(data)/1024**2:.0f}MB")
        future = self._io_executor.submit(self._write_bytes, data, full_save_file_name)
        self._pending_writes.append(_PendingWrite(future, save_file_name, file_keys))

    def _write_bytes(self, data: bytes, file_path: str):
        t0 = __import__('time').time()
        with SafeWriteUmask(umask=0o377):
            with open(file_path, 'wb') as f:
                f.write(data)
        t_io = (__import__('time').time() - t0) * 1000
        self.logger.info(f"[Safetensors-save-async] Done {file_path}: io={t_io:.0f}ms, "
                         f"size={len(data)/1024**2:.0f}MB")

    def close(self) -> None:
        if self.wait_save_keys:
            self.save_one_file()

        if self._pending_writes:
            t_wait = __import__('time').time()
            self.logger.info(f"[Safetensors-save-async] Waiting for {len(self._pending_writes)} pending writes...")
            for pw in self._pending_writes:
                pw.future.result()
            self._pending_writes.clear()
            self.logger.info(f"[Safetensors-save-async] All writes done, "
                             f"waited {(__import__('time').time() - t_wait) * 1000:.0f}ms")
        self._io_executor.shutdown(wait=True)

        for i in range(self._save_count):
            src_file = os.path.join(self.save_directory, f"{self.save_prefix}-{i + 1:05d}{FILE_TMP_SUFFIX}")
            if self._save_count <= 99999:
                dst_file_name = f"{self.save_prefix}-{i + 1:05d}-of-{self._save_count:05d}.safetensors"
            else:
                dst_file_name = f"{self.save_prefix}-{i + 1}-of-{self._save_count}.safetensors"
            dst_file = os.path.join(self.save_directory, dst_file_name)
            shutil.move(src_file, dst_file)
            self.logger.debug(f"{src_file} -> {dst_file}")
        self.logger.debug(f'Save .safetensors to {self.save_directory} successfully')

        self.save_index()
        self.logger.info(f'Save safetensors files to {self.save_directory} successfully')
