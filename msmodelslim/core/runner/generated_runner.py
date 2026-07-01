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

import gc
from typing import List, Optional, Any, Generator

import torch
from torch import distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from msmodelslim.core.base.protocol import ProcessRequest, BatchProcessRequest, DataUnit
from msmodelslim.core.const import DeviceType
from msmodelslim.core.runner.base import BaseRunner
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.processor import AutoProcessorConfig
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.cache import to_device
from msmodelslim.utils.cache.memory import load_cached
from msmodelslim.utils.exception import ToDoError, UnsupportedError, InvalidDatasetError, SecurityError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.memory import get_device_allocated_memory, get_device_reserved_memory, format_memory_size

KEY_DATA_LOADER = "data_loader"


def init_pipeline_generators(
    pipeline_interface: PipelineInterface,
    model: nn.Module,
    calib_data: Optional[List[Any]],
    use_forward_pipeline: bool,
) -> List[Generator[ProcessRequest, Any, None]]:
    """Create one generator per calibration sample (forward) or a single visit generator."""
    if use_forward_pipeline:
        if calib_data is None:
            raise InvalidDatasetError("Calib data is needed because pipeline contains non-data-free processors")
        dataloader = get_input_datas(pipeline_interface, calib_data)
        device = next(model.parameters()).device
        return [pipeline_interface.generate_model_forward(model, to_device(data, device)) for data in dataloader]
    return [pipeline_interface.generate_model_visit(model)]


def advance_pipeline_generators(
    generators: List[Generator[ProcessRequest, Any, None]],
    inputs: Optional[List[Any]],
) -> Optional[List[ProcessRequest]]:
    """Advance shared generators by one step. Returns None when all are exhausted."""
    send_values = inputs if inputs else [None] * len(generators)
    requests: List[ProcessRequest] = []
    for gen, response in zip(generators, send_values):
        try:
            requests.append(gen.send(response))
        except StopIteration:
            return None
    if not requests:
        raise SecurityError('requests cannot be empty')
    return requests


class GeneratedProcessUnit:
    def __init__(
        self,
        model: nn.Module,
        processor: AutoSessionProcessor,
        data_recorder: Optional[DataUnit],
    ):
        self.model = model
        self.processor = processor
        self.data_recorder = data_recorder

    def __repr__(self):
        return self.processor.__repr__()

    def pre_run(self):
        self.processor.pre_run()

    def post_run(self):
        self.processor.post_run()

    def run_step(self, batch_request: BatchProcessRequest) -> None:
        get_logger().info('Run processor %s for "%s"', self.processor, batch_request.name)

        self.processor.preprocess(batch_request)
        self.processor.process(batch_request)
        self.processor.postprocess(batch_request)

        if batch_request.outputs is not None:
            self.data_recorder.output = batch_request.outputs

        if hasattr(torch, 'npu'):
            gc.collect()
            torch.npu.empty_cache()
            get_logger().debug(
                "After run step for %s: allocated=%s, reserved=%s",
                self.processor,
                format_memory_size(get_device_allocated_memory()),
                format_memory_size(get_device_reserved_memory()),
            )
        elif hasattr(torch, 'cuda'):
            gc.collect()
            torch.cuda.empty_cache()
            get_logger().debug(
                "After run step for %s: allocated=%s, reserved=%s",
                self.processor,
                format_memory_size(get_device_allocated_memory()),
                format_memory_size(get_device_reserved_memory()),
            )


class GeneratedRunner(BaseRunner):
    def __init__(
        self,
        adapter: PipelineInterface,
    ):
        super().__init__()
        self.process_config_list: List[AutoProcessorConfig] = []
        self.adapter = adapter

    def preprocess_processor(
        self, processor_list: List[AutoProcessorConfig], model: nn.Module, device: DeviceType = DeviceType.NPU
    ):
        pass

    def add_processor(self, processor_cfg: AutoProcessorConfig, append: bool = True):
        if append:
            self.process_config_list.append(processor_cfg)
        else:
            self.process_config_list.insert(0, processor_cfg)

    def build_process_unit(
        self,
        config_list: List[AutoProcessorConfig],
        model: nn.Module,
        adapter: PipelineInterface,
        data_recorder: DataUnit,
        calib_data: Optional[List[Any]] = None,
    ) -> List[GeneratedProcessUnit]:
        processors: List[AutoSessionProcessor] = []
        for processor_config in config_list:
            processor = AutoSessionProcessor.from_config(model, processor_config, adapter)
            processors.append(processor)

        enable_kv_cache(model, adapter, processors)

        process_unit: List[GeneratedProcessUnit] = []
        for processor in processors:
            process_unit.append(
                GeneratedProcessUnit(
                    model=model,
                    processor=processor,
                    data_recorder=data_recorder,
                )
            )
        return process_unit

    def run(
        self,
        model: nn.Module = None,
        calib_data: Optional[List[Any]] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ):
        # to avoid oom
        _ = get_input_datas(self.adapter, calib_data, device)

        if model is None:
            get_logger().info('Start to init model')
            model = self.adapter.init_model(device=device)
            get_logger().info('Init model success')

        processor_list = self.process_config_list.copy()
        self.preprocess_processor(processor_list, model, device)

        data_recorder = DataUnit(None, None)
        process_unit = self.build_process_unit(
            processor_list, model=model, adapter=self.adapter, calib_data=calib_data, data_recorder=data_recorder
        )

        self.generated_schedule(process_unit, data_recorder, model, calib_data)

    @torch.no_grad()
    def generated_schedule(
        self,
        process_unit: List[GeneratedProcessUnit],
        data_recorder: DataUnit,
        model: nn.Module,
        calib_data: Optional[List[Any]] = None,
    ):
        """
        使用生成式前向/访问函数运行模型。

        每条校准数据只创建一个 generator，所有 processor 共享同一条 yield 调度序列。
        顺序：pre_run → init_pipeline_generators → 调度循环。
        每个调度步：先推进 shared generators 一步，再依次运行各 processor。
        """
        get_logger().info("Scheduler %d unit: %s", len(process_unit), process_unit)

        use_forward_pipeline = any(not unit.processor.is_data_free() for unit in process_unit)
        get_logger().info(
            "Pipeline generator mode: %s",
            "forward (calibration)" if use_forward_pipeline else "visit (data-free)",
        )

        _ = [unit.pre_run() for unit in process_unit]

        shared_generators = init_pipeline_generators(
            self.adapter,
            model,
            calib_data,
            use_forward_pipeline,
        )
        get_logger().info(
            "Pipeline generators: %d (processors: %d)",
            len(shared_generators),
            len(process_unit),
        )

        while True:
            requests = advance_pipeline_generators(shared_generators, data_recorder.input)
            if requests is None:
                break

            batch_request = BatchProcessRequest(
                name=requests[0].name,
                module=requests[0].module,
                datas=[
                    (
                        request.args,
                        request.kwargs,
                    )
                    for request in requests
                ],
                outputs=None,
            )

            for unit in process_unit:
                unit.run_step(batch_request)

            data_recorder.input = data_recorder.output
            data_recorder.output = None

        _ = [unit.post_run() for unit in process_unit]


def enable_kv_cache(model: nn.Module, adapter: PipelineInterface, processors: List[AutoSessionProcessor]):
    need_kv_cache = any((processor.need_kv_cache() for processor in processors))
    get_logger().info("KV cache requirement: %s", need_kv_cache)
    try:
        adapter.enable_kv_cache(model, need_kv_cache)
    except (AttributeError, NotImplementedError, ToDoError) as e:
        if need_kv_cache:
            raise UnsupportedError("Some processors need enable kv cache, but failed to enable kv cache") from e
        else:
            get_logger().warning("Failed to disable kv cache, this may cause more memory usage")


def get_input_datas(
    model_adapter: PipelineInterface,
    calib_data: Optional[List[Any]] = None,
    dev_type: DeviceType = DeviceType.NPU,
):
    return load_cached(key=KEY_DATA_LOADER, init_func=_get_input_datas, args=(model_adapter, calib_data, dev_type))


def _get_input_datas(
    model_adapter: PipelineInterface,
    calib_data: Optional[List[Any]] = None,
    dev_type: DeviceType = DeviceType.NPU,
) -> DataLoader:
    get_logger().info('Start to handle dataset')
    input_datas = model_adapter.handle_dataset(calib_data, dev_type)
    data_loader = _create_dataloader(input_datas, 0, 1, 1)
    get_logger().info('Handle dataset success')
    return data_loader


def _create_dataloader(dataset, rank, world_size, batch_size) -> DataLoader:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return dataset
    sampler = DistributedSampler(dataset, shuffle=False)
    return DataLoader(dataset, sampler=sampler, batch_size=None)
