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

import functools
import inspect
import json
import os
import shutil
from typing import Dict, Any, Optional, List, Literal

import torch
import torch.distributed as dist
from torch import nn

from ascend_utils.common.security.path import json_safe_dump
from msmodelslim import logger
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.distributed import DistHelper, get_distributed_task_work_queue
from msmodelslim.utils.logging import logger_setter, get_logger
from .ascendv1 import AscendV1Saver, AscendV1Config, ASCENDV1_DESC_JSON_NAME, copy_files, remove_quantization_config
from .interface import AscendV1SaveInterface
from .saver import _convert_hookir_to_wrapper
from .utils.json import JsonWriter


class DistributedAscendV1Config(AscendV1Config):
    """
    支持分布式保存的 ascendV1 量化模型保存器配置。
    
    该类继承自 AscendV1Config，用于在分布式模式下自动选择 DistributedAscendV1Saver。
    """
    type: Literal['ascendv1_saver_distributed'] = "ascendv1_saver_distributed"


def convert_to_distributed_config_if_needed(configs: List[AscendV1Config]) -> List:
    """
    如果启用了分布式，将列表中的 AscendV1Config 转换为 DistributedAscendV1Config
    
    Args:
        configs: 配置对象列表
        
    Returns:
        转换后的配置对象列表
    """
    if not dist.is_initialized() or not configs:
        return configs
    
    converted_configs = []
    for cfg in configs:
        if isinstance(cfg, AscendV1Config) and not isinstance(cfg, DistributedAscendV1Config):
            distributed_cfg = DistributedAscendV1Config(
                type="ascendv1_saver_distributed",
                save_directory=cfg.save_directory,
                part_file_size=cfg.part_file_size,
                ext=cfg.ext
            )
            converted_configs.append(distributed_cfg)
            logger.info(f"Converted AscendV1Config to DistributedAscendV1Config for distributed saving")
        else:
            converted_configs.append(cfg)
    
    return converted_configs


def save_this_rank_only():
    """
    该函数用于装饰on_xxx系列方法，用于在分布式模式下，过滤掉不应属于当前rank的保存动作。
    
    该装饰器会自动判断是否属于当前rank，若不属于当前rank，则不会调用被装饰的函数。
    """

    def decorator(func):
        # check function signature
        if inspect.signature(func).parameters.keys() != {'self', 'prefix', 'module'}:
            raise ValueError(
                f"Function {func.__name__} has incorrect signature that cannot be decorated by save_this_rank_only")

        @functools.wraps(func)
        def wrapper(self_instance: "DistributedAscendV1Saver", prefix: str, module: nn.Module) -> None:
            if not dist.is_initialized():
                func(self_instance, prefix, module)
                return
            
            if self_instance.dist_helper is None:
                if dist.get_rank() == 0:
                    func(self_instance, prefix, module)
                return

            is_local_only = self_instance.dist_helper.is_local_only(prefix)
            is_in_shared_modules_slice = prefix in self_instance.shared_modules_slice
            save_on_this_rank = is_local_only or is_in_shared_modules_slice

            if not save_on_this_rank:
                return

            func(self_instance, prefix, module)
            return

        return wrapper

    return decorator


def decorate_on_methods(cls):
    """
    类装饰器：自动为所有以 'on_' 开头的方法添加 save_this_rank_only 装饰器
    """

    @functools.wraps(cls, updated=())
    def wrapper_class():
        # 获取所有以 'on_' 开头的方法，包括继承的方法
        for attr_name in dir(cls):
            if attr_name.startswith('on_') and callable(getattr(cls, attr_name)):
                attr = getattr(cls, attr_name)
                # 检查是否是实例方法、类方法或静态方法
                if hasattr(attr, '__func__'):  # 实例方法
                    # 对于继承的方法，也需要装饰，但要避免重复装饰
                    # 检查方法是否已经被 save_this_rank_only 装饰过
                    if not hasattr(attr, '__wrapped__') or 'save_this_rank_only' not in str(attr):
                        setattr(cls, attr_name, save_this_rank_only()(attr))
                elif inspect.isfunction(attr):  # 类方法或静态方法
                    if not hasattr(attr, '__wrapped__') or 'save_this_rank_only' not in str(attr):
                        setattr(cls, attr_name, save_this_rank_only()(attr))
        return cls
    
    return wrapper_class()


class _BypassFilterHelper:
    """替换 dist_helper 用，使 save_this_rank_only 装饰器允许所有模块保存（queue 已负责分发）。"""
    @staticmethod
    def is_local_only(name: str) -> bool:
        return True


@QABCRegistry.register(dispatch_key=DistributedAscendV1Config, abc_class=AutoSessionProcessor)
@logger_setter(prefix='msmodelslim.saver.ascend_v1_distributed')  # 4-level: msmodelslim.core.quant_service.modelslim_v1
@decorate_on_methods  # 自动装饰所有 on_xxx 方法
class DistributedAscendV1Saver(AscendV1Saver):
    """
    支持分布式保存的 ascendV1 量化模型保存器。
    
    该类继承自 AscendV1Saver，并添加了分布式保存支持。
    在分布式模式下，每个rank会保存自己的部分到独立的目录中，最后在rank 0上合并所有文件。
    """

    def __init__(self, model: nn.Module, config: AscendV1Config, adapter: object, **kwargs: Dict[str, Any]):
        super().__init__(model, config, adapter, **kwargs)

        self.save_directory = self.get_rank_save_directory() if dist.is_initialized() else config.save_directory

        self.json_writer = JsonWriter(self.save_directory, ASCENDV1_DESC_JSON_NAME)
        self.safetensors_writer = self.get_safetensors_writer(config)

        self.dist_helper: Optional[DistHelper] = None
        self.shared_modules_slice: Optional[List[str]] = None
        if dist.is_initialized():
            self.file_mappings = [{} for _ in range(dist.get_world_size())]
        else:
            self.file_mappings = [{}]

    def support_distributed(self) -> bool:
        return True

    def preprocess(self, request: BatchProcessRequest) -> None:
        if dist.is_initialized():
            self.prepare_for_distributed(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        prefix, module = request.name, request.module
        _convert_hookir_to_wrapper(module)
        sub_modules = list(module.named_modules(memo=self.processed_modules, prefix=prefix))

        queue = get_distributed_task_work_queue()
        if dist.is_initialized() and queue is not None:
            world_size = dist.get_world_size()
            rank = dist.get_rank()

            # 把层自身（第一个条目，含 layernorm 等）分给 rank 0
            if sub_modules:
                self._process_module_maybe_wrapper_ir(sub_modules[0][0], sub_modules[0][1])

            # 子模块通过 queue 分发；保存时绕过 save_this_rank_only 装饰器
            # （queue 已负责分发，装饰器的 shared_modules_slice 分配与之冲突）
            # 用 True 版 is_local_only 的 helper 替换，使装饰器不过滤
            saved_helper = getattr(self, 'dist_helper', None)
            saved_slice = getattr(self, 'shared_modules_slice', None)
            self.dist_helper = _BypassFilterHelper()
            self.shared_modules_slice = []
            child_modules = sub_modules[1:]
            if rank == 0:
                for name, _ in child_modules:
                    queue.put(name)
                for _ in range(world_size):
                    queue.put(None)

            processed = 0
            while True:
                try:
                    name = queue.get(timeout=300)
                except Exception:
                    break
                if name is None:
                    break
                sub_module = module.get_submodule(name[len(prefix) + 1:] if name.startswith(prefix) else name)
                self._process_module_maybe_wrapper_ir(name, sub_module)
                processed += 1

            self.dist_helper = saved_helper
            self.shared_modules_slice = saved_slice

            get_logger().info(
                "[DistributedSave] layer=%s rank=%d processed=%d/%d",
                prefix, rank, processed, len(child_modules),
            )
        else:
            for name, sub_module in sub_modules:
                self._process_module_maybe_wrapper_ir(name, sub_module)

        self.cleanup_for_distributed()

    def prepare_for_distributed(self, request: BatchProcessRequest) -> None:
        self.dist_helper = DistHelper(request.module, prefix=request.name)
        self.shared_modules_slice = self.dist_helper.get_shared_modules_slice()

    def cleanup_for_distributed(self) -> None:
        self.dist_helper = None

    def _distributed_save_submodules(self, module_names: List[str]) -> None:
        """通过共享队列或静态轮询分发子模块保存任务。"""
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        queue = get_distributed_task_work_queue()

        if queue is not None:
            if rank == 0:
                for name in module_names:
                    queue.put(name)
                for _ in range(world_size):
                    queue.put(None)

            get_logger().info(
                "[DistributedSave] queue mode start: total_tasks=%d rank=%d",
                len(module_names), rank,
            )
            processed = 0
            while True:
                try:
                    name = queue.get(timeout=300)
                except Exception:
                    get_logger().warning(
                        "[DistributedSave] queue get timeout, rank=%d processed=%d",
                        rank, processed,
                    )
                    break
                if name is None:
                    break
                module = self.model.get_submodule(name)
                self._process_module_maybe_wrapper_ir(name, module)
                processed += 1
            get_logger().info(
                "[DistributedSave] queue mode done: rank=%d processed=%d",
                rank, processed,
            )
        else:
            # 无共享队列 → 静态轮询
            for idx in range(rank, len(module_names), world_size):
                name = module_names[idx]
                module = self.model.get_submodule(name)
                self._process_module_maybe_wrapper_ir(name, module)

    def _sync_save_metadata(self) -> None:
        """DTS 分发后各 rank 看到部分状态，all_gather 合并。"""
        world_size = dist.get_world_size()

        gathered_types = [''] * world_size
        dist.all_gather_object(gathered_types, self.model_quant_type)
        for t in gathered_types:
            if t and t in self.QUANT_TYPE_PRIORITY:
                self.update_quant_type(t)

        gathered_gs = [0] * world_size
        dist.all_gather_object(gathered_gs, self.group_size)
        self.group_size = max(gathered_gs)

        gathered_ja = [{}] * world_size
        dist.all_gather_object(gathered_ja, self.json_append)
        merged = {}
        for ja in gathered_ja:
            merged.update(ja)
        self.json_append = merged

        gathered_qi = [None] * world_size
        dist.all_gather_object(gathered_qi, self.quarot_info)
        for qi in gathered_qi:
            if qi is not None:
                self.quarot_info = qi
                break

        gathered_opt = [{}] * world_size
        dist.all_gather_object(gathered_opt, self.json_optional_infos)
        merged_opt = {}
        for opt in gathered_opt:
            merged_opt.update(opt)
        self.json_optional_infos = merged_opt

    def get_rank_save_directory(self) -> str:
        return os.path.join(self.config.save_directory, f"rank_{dist.get_rank()}")

    def post_run(self) -> None:
        _convert_hookir_to_wrapper(self.model)

        # 收集未被 postprocess 处理过的全局模块（权重不在 meta device 上）
        global_modules = list(self.model.named_modules(memo=self.processed_modules))

        if dist.is_initialized():
            module_names = [name for name, _ in global_modules]
            # post_run 也需要绕过装饰器——queue 已负责分发
            saved_helper = getattr(self, 'dist_helper', None)
            saved_slice = getattr(self, 'shared_modules_slice', None)
            self.dist_helper = _BypassFilterHelper()
            self.shared_modules_slice = []
            self._distributed_save_submodules(module_names)
            self.dist_helper = saved_helper
            self.shared_modules_slice = saved_slice
            self._sync_save_metadata()
        else:
            for name, sub_module in global_modules:
                self._process_module_maybe_wrapper_ir(name, sub_module)

        for key, val in self.json_append.items():
            self.json_writer.write(key, val)

        if self.quarot_info is not None:
            self.metadata['quarot'] = self.quarot_info.get_quarot_save_info()

        self.json_writer.write("version", self.version)
        self.json_writer.write("model_quant_type", self.model_quant_type)
        self.json_writer.write("metadata", self.metadata)
        self.json_writer.write("group_size", self.group_size)
        self.json_writer.write("optional", {
            scope: scope_info.model_dump(mode='json')
            for scope, scope_info in self.json_optional_infos.items()
        })

        self.json_writer.close()
        self.safetensors_writer.close()

        if self.support_distributed() and dist.is_initialized():
            self.merge_ranks()
        
        if dist.get_rank() != 0:
            return

        copy_files(self.adapter.model_path, self.config.save_directory)
        remove_quantization_config(self.config.save_directory)

        if isinstance(self.adapter, AscendV1SaveInterface):
            self.adapter.ascendv1_save_postprocess(self.model, self.config.save_directory)

    def merge_ranks(self) -> None:
        """合并所有rank保存的文件"""

        # 统计所有rank的文件数量
        file_counts = [torch.zeros(1, dtype=torch.int64)] * dist.get_world_size()
        local_count = len([f for f in os.listdir(self.save_directory) if f.endswith('.safetensors')])
        dist.all_gather_object(file_counts, local_count)
        
        dist.barrier()

        if dist.get_rank() != 0:
            return
        
        # 合并所有rank的文件
        self._merge_safetensor_files(file_counts)
        self._merge_index_files()
        self._merge_json_files()
        self._cleanup_rank_dirs()
        
        get_logger().info(f"Merge ranks completed successfully. Final weights saved to: {self.config.save_directory}")
        
    def _merge_safetensor_files(self, file_counts):
        """合并所有rank的safetensors文件"""
        file_name_prefix = self.safetensors_writer.save_prefix
        total_files = sum(file_counts)

        for rank in range(dist.get_world_size()):
            rank_dir = os.path.join(self.config.save_directory, f"rank_{rank}")
            safetensors_files = sorted([f for f in os.listdir(rank_dir) if f.endswith('.safetensors')])

            offset = sum(file_counts[:rank])

            for i, file in enumerate(safetensors_files):
                src = os.path.join(rank_dir, file)
                if self.config.part_file_size is None:
                    # 单文件模式：各 rank 各写一部分，命名带上 rank 避免覆盖
                    # 只有单 rank 时保持原名
                    if total_files == 1:
                        dst = os.path.join(self.config.save_directory, file_name_prefix + ".safetensors")
                    else:
                        dst = os.path.join(self.config.save_directory,
                                           f"{file_name_prefix}-rank_{rank}.safetensors")
                else:
                    dst = os.path.join(self.config.save_directory,
                                       f"{file_name_prefix}-{offset + i + 1:05d}-of-{total_files:05d}.safetensors")
                self.file_mappings[rank][file] = os.path.basename(dst)
                shutil.move(src, dst)

    def _merge_index_files(self):
        """合并所有rank的index文件"""
        index_files = []
        for rank in range(dist.get_world_size()):
            rank_dir = os.path.join(self.config.save_directory, f"rank_{rank}")
            index_file = os.path.join(rank_dir, f"{self.safetensors_writer.save_prefix}.safetensors.index.json")
            if os.path.exists(index_file):
                index_files.append((rank, index_file))
        
        if index_files:
            # 合并index文件
            merged_index = {"metadata": {"total_size": 0}, "weight_map": {}}
            for rank, index_file in index_files:
                with open(index_file, "r") as f:
                    index_data = json.load(f)
                    merged_index["metadata"]["total_size"] += index_data["metadata"]["total_size"]
                    # 更新weight_map中的文件路径
                    for key, value in index_data["weight_map"].items():
                        # 从原始路径中提取文件名
                        original_file = os.path.basename(value)
                        # 使用对应rank的文件映射查找新文件名
                        new_file = self.file_mappings[rank].get(original_file)
                        if new_file is None:
                            logger.warning(f"File {original_file} not found in rank {rank}")
                            continue
                        merged_index["weight_map"][key] = new_file
            
            # 保存合并后的index文件
            final_index_path = os.path.join(
                self.config.save_directory,
                f"{self.safetensors_writer.save_prefix}.safetensors.index.json"
            )
            json_safe_dump(merged_index, final_index_path, indent=2)

    def _merge_json_files(self):
        """合并所有rank的json文件"""
        json_files = []
        for rank in range(dist.get_world_size()):
            rank_dir = os.path.join(self.config.save_directory, f"rank_{rank}")
            json_file = os.path.join(rank_dir, self.json_writer.file_name)
            if os.path.exists(json_file):
                json_files.append(json_file)
        
        if json_files:
            # 合并json文件
            merged_meta = {}
            for json_file in json_files:
                with open(json_file, "r") as f:
                    meta = json.load(f)
                    merged_meta.update(meta)
            
            # 对键进行排序
            sorted_meta = dict(sorted(merged_meta.items()))

            # 保存合并后的json文件
            final_json_path = os.path.join(self.config.save_directory, self.json_writer.file_name)
            json_safe_dump(sorted_meta, final_json_path, indent=2)

    def _cleanup_rank_dirs(self):
        """清理所有rank的保存目录"""
        for rank in range(dist.get_world_size()):
            rank_dir = os.path.join(self.config.save_directory, f"rank_{rank}")
            shutil.rmtree(rank_dir)
