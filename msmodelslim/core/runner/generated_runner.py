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
from typing import Any, Generator, List, Optional

import torch
from torch import distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from msmodelslim.core.base.protocol import BatchProcessRequest, ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.runner.base import BaseRunner
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.core.runner.optional_interface import (
    HeterogeneousScheduleOptionalInterface,
    OutputPropagateOptionalInterface,
)
from msmodelslim.core.runner.pausable_forward import pausable_forward_identity
from msmodelslim.core.runner.run import Run, RunGroup
from msmodelslim.core.runner.run_protocol import (
    Continue,
    ReplaceOutput,
    RunCompleted,
    TargetBatch,
)
from msmodelslim.processor import AutoProcessorConfig
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.cache import to_device
from msmodelslim.utils.cache.memory import load_cached
from msmodelslim.utils.exception import (
    ConfigError,
    InvalidDatasetError,
    SecurityError,
    ToDoError,
    UnexpectedError,
    UnsupportedError,
)
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.memory import (
    format_memory_size,
    get_device_allocated_memory,
    get_device_reserved_memory,
)

KEY_DATA_LOADER = "data_loader"


def init_pipeline_generators(
    pipeline_interface: PipelineInterface,
    model: nn.Module,
    calib_data: Optional[List[Any]],
    use_forward_pipeline: bool,
    run_id: str = "generated-run",
) -> List[Generator[ProcessRequest, Any, None]]:
    """Create one compatible generator per sample, preserving existing adapters."""
    if use_forward_pipeline:
        if calib_data is None:
            raise InvalidDatasetError("Calib data is needed because pipeline contains non-data-free processors")
        dataloader = get_input_datas(pipeline_interface, calib_data)
        device = next(model.parameters()).device
        generators = []
        for index, data in enumerate(dataloader):
            with pausable_forward_identity(run_id, f"sample-{index}"):
                generator = pipeline_interface.generate_model_forward(
                    model,
                    to_device(data, device),
                )
            generators.append(generator)
        return generators
    return [pipeline_interface.generate_model_visit(model)]


def advance_pipeline_generators(
    generators: List[Generator[ProcessRequest, Any, None]],
    inputs: Optional[List[Any]],
    processor_names: Optional[List[str]] = None,
) -> Optional[List[ProcessRequest]]:
    """Legacy lockstep helper retained for callers outside GeneratedRunner."""
    send_values = inputs if inputs else [None] * len(generators)
    requests: List[ProcessRequest] = []
    exhausted_indices: List[int] = []
    for index, (generator, response) in enumerate(zip(generators, send_values)):
        try:
            requests.append(generator.send(response))
        except StopIteration:
            exhausted_indices.append(index)
    if exhausted_indices:
        if len(exhausted_indices) == len(generators):
            return None
        active_indices = [index for index in range(len(generators)) if index not in exhausted_indices]
        processor_context = f"; shared processors={processor_names}" if processor_names else ""
        raise UnexpectedError(
            "Pipeline generators ended out of sync: "
            f"generator(s) {exhausted_indices} exhausted before generator(s) "
            f"{active_indices}{processor_context}.",
            action="Ensure every calibration sample yields the same model pipeline.",
        )
    if not requests:
        raise SecurityError("requests cannot be empty")
    return requests


class GeneratedProcessUnit:
    """Bind one existing processor to GeneratedRunner's shared target batches."""

    def __init__(
        self,
        model: nn.Module,
        processor: AutoSessionProcessor,
    ):
        self.model = model
        self.processor = processor

    def __repr__(self):
        return self.processor.__repr__()

    def pre_run(self):
        self.processor.pre_run()

    def post_run(self):
        self.processor.post_run()

    def run_step(self, batch_request: BatchProcessRequest) -> None:
        get_logger().info(
            'Run processor %s for "%s"',
            self.processor,
            batch_request.name,
        )
        self.processor.preprocess(batch_request)
        self.processor.process(batch_request)
        self.processor.postprocess(batch_request)
        if hasattr(torch, "npu"):
            gc.collect()
            torch.npu.empty_cache()
            get_logger().debug(
                "After run step for %s: allocated=%s, reserved=%s",
                self.processor,
                format_memory_size(get_device_allocated_memory()),
                format_memory_size(get_device_reserved_memory()),
            )
        elif hasattr(torch, "cuda"):
            gc.collect()
            torch.cuda.empty_cache()
            get_logger().debug(
                "After run step for %s: allocated=%s, reserved=%s",
                self.processor,
                format_memory_size(get_device_allocated_memory()),
                format_memory_size(get_device_reserved_memory()),
            )


class GeneratedRunner(BaseRunner):
    """Own processor scheduling above a strict same-stage sample RunGroup."""

    def __init__(self, adapter: PipelineInterface, propagate: bool = True):
        super().__init__()
        self.process_config_list: List[AutoProcessorConfig] = []
        self.adapter = adapter
        self.propagate = propagate

    def preprocess_processor(
        self,
        processor_list: List[AutoProcessorConfig],
        model: nn.Module,
        device: DeviceType = DeviceType.NPU,
    ):
        pass

    def add_processor(
        self,
        processor_cfg: AutoProcessorConfig,
        append: bool = True,
    ):
        if append:
            self.process_config_list.append(processor_cfg)
        else:
            self.process_config_list.insert(0, processor_cfg)

    def build_process_unit(
        self,
        config_list: List[AutoProcessorConfig],
        model: nn.Module,
        adapter: PipelineInterface,
        calib_data: Optional[List[Any]] = None,
    ) -> List[GeneratedProcessUnit]:
        _ = calib_data
        processors = [
            AutoSessionProcessor.from_config(model, processor_config, adapter) for processor_config in config_list
        ]
        enable_kv_cache(model, adapter, processors)
        return [
            GeneratedProcessUnit(
                model=model,
                processor=processor,
            )
            for processor in processors
        ]

    def run(
        self,
        model: nn.Module = None,
        calib_data: Optional[List[Any]] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ):
        _ = device_indices
        _ = get_input_datas(self.adapter, calib_data, device)
        if model is None:
            get_logger().info("Start to init model")
            model = self.adapter.init_model(device=device)
            get_logger().info("Init model success")
        processor_list = self.process_config_list.copy()
        self.preprocess_processor(processor_list, model, device)
        process_units = self.build_process_unit(
            processor_list,
            model=model,
            adapter=self.adapter,
            calib_data=calib_data,
        )
        self.generated_schedule(process_units, model, calib_data)

    @torch.no_grad()
    def generated_schedule(
        self,
        process_units: List[GeneratedProcessUnit],
        model: nn.Module,
        calib_data: Optional[List[Any]] = None,
    ):
        """Run existing processors over strict same-target sample barriers."""
        get_logger().info("Scheduler %d unit: %s", len(process_units), process_units)
        get_logger().info("Runner propagate=%s", self.propagate)
        use_forward_pipeline = any(not unit.processor.is_data_free() for unit in process_units)
        get_logger().info(
            "Pipeline generator mode: %s",
            "forward (calibration)" if use_forward_pipeline else "visit (data-free)",
        )
        for unit in process_units:
            unit.pre_run()
        generators = init_pipeline_generators(
            self.adapter,
            model,
            calib_data,
            use_forward_pipeline,
        )
        group = self._build_run_group(generators, adapter=self.adapter)
        completed = False
        try:
            group.start()
            while True:
                result = group.next_target()
                if isinstance(result, RunCompleted):
                    completed = True
                    break
                decision = self._run_target(result, process_units)
                group.resume(decision)
        except UnexpectedError as error:
            if "ended before barrier" in str(error):
                raise UnexpectedError(
                    f"Pipeline generators ended out of sync: {error}; "
                    f"shared processors={[repr(unit.processor) for unit in process_units]}.",
                    action="Ensure every calibration sample yields the same model pipeline.",
                ) from error
            raise
        finally:
            group.close()
        if completed:
            for unit in process_units:
                unit.post_run()

    @staticmethod
    def _build_run_group(
        generators: List[Generator[ProcessRequest, Any, None]],
        adapter: Optional[PipelineInterface] = None,
    ) -> RunGroup:
        runs = [
            Run(
                f"sample-{index}",
                generator,
                default_stage="process",
                run_id="generated-run",
            )
            for index, generator in enumerate(generators)
        ]
        phase_order = None
        if isinstance(adapter, HeterogeneousScheduleOptionalInterface) and adapter.allow_heterogeneous_schedule():
            phase_order = tuple(adapter.get_target_phase_order())
            if not phase_order:
                raise ConfigError(
                    "heterogeneous schedule requires a non-empty get_target_phase_order()",
                    action="Return coarse phase patterns such as ('audio_tower', 'visual', 'model.layers.*')",
                )
            get_logger().info(
                "Heterogeneous sample scheduling enabled with phase_order=%s",
                list(phase_order),
            )
        return RunGroup("generated-samples", runs, phase_order=phase_order)

    def _run_target(
        self,
        target_batch: TargetBatch,
        process_units: List[GeneratedProcessUnit],
    ):
        batch_request = BatchProcessRequest(
            name=("" if target_batch.target.path == "<root>" else target_batch.target.path),
            module=target_batch.module,
            datas=[(event.args, dict(event.kwargs)) for event in target_batch.events],
            outputs=None,
            target_id=target_batch.target.path,
            occurrence=target_batch.target.occurrence,
            stage=target_batch.target.stage,
            branch=target_batch.target.branch,
        )
        for unit in process_units:
            unit.run_step(batch_request)
        outputs = batch_request.outputs
        propagate = self.propagate
        if (
            propagate
            and isinstance(self.adapter, OutputPropagateOptionalInterface)
            and not self.adapter.should_propagate_output(batch_request.name)
        ):
            # Layer-wise offload may have moved the module to CPU; Continue runs
            # the native block on the worker and needs the residual-stream device.
            self._reload_module_for_continue(batch_request)
            return Continue()
        if (not propagate) or outputs is None:
            return Continue()
        if isinstance(self.adapter, OutputPropagateOptionalInterface):
            outputs = list(self.adapter.adapt_propagated_outputs(batch_request.name, outputs))
            batch_request.outputs = outputs
        if len(outputs) != len(target_batch.events):
            raise UnexpectedError(
                f"target={target_batch.target} processor output count "
                f"expected={len(target_batch.events)} actual={len(outputs)}"
            )
        return ReplaceOutput({event.lane_id: output for event, output in zip(target_batch.events, outputs)})

    @staticmethod
    def _reload_module_for_continue(batch_request: BatchProcessRequest) -> None:
        """Move a just-offloaded module back onto the paused block's input device."""
        module = batch_request.module
        if module is None:
            return
        ref = None
        for args, kwargs in batch_request.datas or []:
            for value in (*args, *kwargs.values()):
                if isinstance(value, torch.Tensor):
                    ref = value
                    break
                if isinstance(value, (tuple, list)):
                    for item in value:
                        if isinstance(item, torch.Tensor):
                            ref = item
                            break
                if ref is not None:
                    break
            if ref is not None:
                break
        if ref is None:
            return
        module.to(ref.device)


def enable_kv_cache(
    model: nn.Module,
    adapter: PipelineInterface,
    processors: List[AutoSessionProcessor],
):
    need_kv_cache = any(processor.need_kv_cache() for processor in processors)
    get_logger().info("KV cache requirement: %s", need_kv_cache)
    try:
        adapter.enable_kv_cache(model, need_kv_cache)
    except (AttributeError, NotImplementedError, ToDoError) as error:
        if need_kv_cache:
            raise UnsupportedError("Some processors need enable kv cache, but failed to enable kv cache") from error
        get_logger().warning("Failed to disable kv cache, this may cause more memory usage")


def get_input_datas(
    model_adapter: PipelineInterface,
    calib_data: Optional[List[Any]] = None,
    dev_type: DeviceType = DeviceType.NPU,
):
    return load_cached(
        key=KEY_DATA_LOADER,
        init_func=_get_input_datas,
        args=(model_adapter, calib_data, dev_type),
    )


def _get_input_datas(
    model_adapter: PipelineInterface,
    calib_data: Optional[List[Any]] = None,
    dev_type: DeviceType = DeviceType.NPU,
) -> DataLoader:
    get_logger().info("Start to handle dataset")
    input_datas = model_adapter.handle_dataset(calib_data, dev_type)
    data_loader = _create_dataloader(input_datas, 0, 1, 1)
    get_logger().info("Handle dataset success")
    return data_loader


def _create_dataloader(dataset, rank, world_size, batch_size) -> DataLoader:
    _ = (rank, world_size, batch_size)
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return dataset
    sampler = DistributedSampler(dataset, shuffle=False)
    return DataLoader(dataset, sampler=sampler, batch_size=None)
