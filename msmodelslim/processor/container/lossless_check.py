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
MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import operator
import random
from collections import defaultdict
from fnmatch import fnmatchcase
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
)

import torch
from torch import distributed as dist
from torch import nn
from pydantic import AfterValidator, Field

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import (
    AutoProcessorConfig,
    AutoProcessorConfigList,
    AutoSessionProcessor,
)
from msmodelslim.utils.exception import SchemaValidateError, UnexpectedError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.validation.pydantic import non_empty_string, validate_str_length

from .lossless_protocol import (
    LosslessCheckSession,
    LosslessCheckTarget,
    LosslessCheckableProcessor,
    StructureIORecord,
    clone_tree,
)


class LosslessCheckProcessorConfig(AutoProcessorConfig):
    type: Literal["lossless_check"] = "lossless_check"
    configs: AutoProcessorConfigList = Field(min_length=1)
    patterns: List[
        Annotated[
            str,
            AfterValidator(non_empty_string),
            AfterValidator(validate_str_length()),
        ]
    ] = Field(default_factory=lambda: ["*"], min_length=1)


class _StructureCapture:
    def __init__(self, request_name: str, targets: Sequence[LosslessCheckTarget]):
        self.request_name = request_name
        self.targets = targets
        self.inputs: Dict[str, List[Tuple[Tuple[Any, ...], dict]]] = defaultdict(list)
        self.outputs: Dict[str, List[Any]] = defaultdict(list)
        self.invocation_order: List[Tuple[str, int]] = []
        self.handles = []

    def __enter__(self):
        for target in self.targets:
            self.handles.append(
                target.module.register_forward_pre_hook(
                    self._make_input_hook(target.name),
                    with_kwargs=True,
                )
            )
            self.handles.append(
                target.module.register_forward_hook(
                    self._make_output_hook(target.name),
                    with_kwargs=True,
                )
            )
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def records(self) -> Dict[str, List[StructureIORecord]]:
        records: Dict[str, List[StructureIORecord]] = {}
        for target in self.targets:
            inputs = self.inputs.get(target.name, [])
            outputs = self.outputs.get(target.name, [])
            count = min(len(inputs), len(outputs))
            records[target.name] = [
                StructureIORecord(
                    request_name=self.request_name,
                    structure_name=target.name,
                    invocation=index,
                    args=inputs[index][0],
                    kwargs=inputs[index][1],
                    output=outputs[index],
                )
                for index in range(count)
            ]
        return records

    def _make_input_hook(self, name):
        def hook(_module, args, kwargs):
            self.invocation_order.append((name, len(self.inputs[name])))
            self.inputs[name].append((clone_tree(args), clone_tree(kwargs)))

        return hook

    def _make_output_hook(self, name):
        def hook(_module, _args, _kwargs, output):
            self.outputs[name].append(clone_tree(output))

        return hook


class _ForwardExecutionState:
    """Keep the extra reference forward deterministic and observationally neutral."""

    def __init__(self, request_module: nn.Module, targets: Sequence[LosslessCheckTarget]):
        self.modules = self._collect_modules(request_module, targets)
        self.training_states = []
        self.python_rng_state = None
        self.cpu_rng_state = None
        self.accelerator_rng_states = {}
        self.keep_advanced_rng = False

    def __enter__(self):
        self.training_states = [(module, module.training) for module in self.modules]
        self.python_rng_state = random.getstate()
        self.cpu_rng_state = torch.get_rng_state().clone()
        self.accelerator_rng_states = self._snapshot_initialized_accelerators()
        for module in self.modules:
            module.training = False
        return self

    def __exit__(self, exc_type, _exc_value, _traceback):
        if exc_type is not None or not self.keep_advanced_rng:
            self.rewind_rng()
        for module, training in self.training_states:
            module.training = training
        return False

    def rewind_rng(self) -> None:
        random.setstate(self.python_rng_state)
        torch.set_rng_state(self.cpu_rng_state)
        for backend, states in self.accelerator_rng_states.values():
            backend.set_rng_state_all(states)

    def commit(self) -> None:
        self.keep_advanced_rng = True

    @staticmethod
    def _collect_modules(
        request_module: nn.Module,
        targets: Sequence[LosslessCheckTarget],
    ) -> List[nn.Module]:
        roots = [request_module, *(target.module for target in targets)]

        modules = []
        seen = set()
        for root in roots:
            if not isinstance(root, nn.Module):
                continue
            for module in root.modules():
                if id(module) not in seen:
                    modules.append(module)
                    seen.add(id(module))
        return modules

    @staticmethod
    def _snapshot_initialized_accelerators():
        states = {}
        for name in ("cuda", "npu"):
            backend = getattr(torch, name, None)
            is_initialized = getattr(backend, "is_initialized", None)
            get_rng_state_all = getattr(backend, "get_rng_state_all", None)
            set_rng_state_all = getattr(backend, "set_rng_state_all", None)
            if (
                backend is not None
                and callable(is_initialized)
                and is_initialized()
                and callable(get_rng_state_all)
                and callable(set_rng_state_all)
            ):
                states[name] = (
                    backend,
                    [state.clone() for state in get_rng_state_all()],
                )
        return states


@QABCRegistry.register(dispatch_key=LosslessCheckProcessorConfig, abc_class=AutoSessionProcessor)
class LosslessCheckProcessor(AutoSessionProcessor):
    """Run request-scoped before/after checks around one or more processors."""

    def __init__(
        self,
        model: nn.Module,
        config: LosslessCheckProcessorConfig,
        adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self.adapter = adapter
        self.processors = [AutoSessionProcessor.from_config(model, cfg, adapter) for cfg in config.configs]
        self.processor_names = [processor.__class__.__name__ for processor in self.processors]
        for processor in self.processors:
            if not isinstance(processor, LosslessCheckableProcessor):
                raise SchemaValidateError(
                    f"{processor.__class__.__name__} does not implement the lossless-check protocol"
                )
        if any(processor.need_kv_cache() for processor in self.processors):
            raise SchemaValidateError("Lossless check does not support processors that require KV cache")
        self.result = self._new_result()
        self.active_capture_count = 0
        self._check_enabled = self._adapter_supports_forward()
        self._declared_targets = set()
        self._executed_targets = set()
        self._unobserved_targets = set()
        self._matched_targets = set()
        self._matched_patterns = set()

    def __repr__(self) -> str:
        return f"LosslessCheckProcessor(processors={self.processor_names})"

    def is_data_free(self) -> bool:
        return not self._check_enabled and all(processor.is_data_free() for processor in self.processors)

    def support_distributed(self) -> bool:
        return False

    def need_kv_cache(self):
        return False

    def preprocess(self, request: BatchProcessRequest) -> None:
        if not self._check_enabled:
            for processor in self.processors:
                processor.preprocess(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        if not self._check_enabled:
            for processor in self.processors:
                processor.postprocess(request)

    def pre_run(self) -> None:
        self.result = self._new_result()
        self._declared_targets.clear()
        self._executed_targets.clear()
        self._unobserved_targets.clear()
        self._matched_targets.clear()
        self._matched_patterns.clear()
        self._check_enabled = self._validate_adapter_forward()
        if self._check_enabled and dist.is_initialized():
            raise SchemaValidateError("Lossless check does not support distributed execution")
        if self._check_enabled:
            for processor in self.processors:
                processor.prepare_lossless_check()
        for processor in self.processors:
            processor.pre_run()

    def _adapter_supports_forward(self) -> bool:
        forward = getattr(self.adapter, "generate_model_forward", None)
        implementation = getattr(forward, "__func__", None)
        return callable(forward) and implementation is not PipelineInterface.generate_model_forward

    def _validate_adapter_forward(self) -> bool:
        if self._adapter_supports_forward():
            return True
        adapter_name = self.adapter.__class__.__name__ if self.adapter is not None else "None"
        self.result.update(
            {
                "passed": None,
                "skipped": True,
                "skip_reason": "adapter_capability_missing",
            }
        )
        get_logger().warning(
            "Lossless check skipped: model adapter %s does not implement generate_model_forward; "
            "nested processors will run without input/output comparison",
            adapter_name,
        )
        self._record_result()
        return False

    def process(self, request: BatchProcessRequest) -> None:
        if not self._check_enabled:
            for processor in self.processors:
                processor.process(request)
            return

        sessions = []
        try:
            for processor in self.processors:
                sessions.append(processor.create_lossless_check_session(request))
            all_targets = self._merge_targets(sessions)
            targets = []
            for target in all_targets:
                matched_patterns = self._matching_patterns(target.name)
                if matched_patterns:
                    targets.append(target)
                    self._matched_targets.add(target.name)
                    self._matched_patterns.update(matched_patterns)
            self._declared_targets.update(target.name for target in targets)
            with _ForwardExecutionState(request.module, all_targets) as execution_state:
                processed_datas = clone_tree(request.datas)
                if not targets:
                    for session in sessions:
                        session.process(request)
                    request.datas = processed_datas
                    self._run_forward(request)
                    execution_state.commit()
                    return

                reference_datas = clone_tree(processed_datas)
                for session in reversed(sessions):
                    reference_datas = session.restore_request_datas(reference_datas)

                reference_request = BatchProcessRequest(
                    name=request.name,
                    module=request.module,
                    datas=reference_datas,
                    outputs=None,
                )
                with _StructureCapture(request.name, targets) as capture:
                    self.active_capture_count = len(capture.handles)
                    self._run_forward(reference_request)
                self.active_capture_count = 0
                reference_records = capture.records()
                reference_order = tuple(capture.invocation_order)

                execution_state.rewind_rng()
                request.datas = processed_datas
                for session in sessions:
                    session.process(request)
                request.datas = processed_datas
                with _StructureCapture(request.name, targets) as capture:
                    self.active_capture_count = len(capture.handles)
                    self._run_forward(request)
                self.active_capture_count = 0
                processed_records = capture.records()
                processed_order = tuple(capture.invocation_order)
                for target in targets:
                    if not reference_records.get(target.name) and not processed_records.get(target.name):
                        if target.name not in self._executed_targets:
                            self._unobserved_targets.add(target.name)
                    else:
                        self._unobserved_targets.discard(target.name)

                self._compare_records(
                    targets,
                    sessions,
                    reference_records,
                    processed_records,
                    reference_order,
                    processed_order,
                )
                if len(targets) == len(all_targets):
                    reference_outputs, aligned_outputs = (
                        reference_request.outputs,
                        request.outputs,
                    )
                    try:
                        for session in reversed(sessions):
                            reference_outputs, aligned_outputs = session.align_request_outputs(
                                reference_outputs,
                                aligned_outputs,
                            )
                    except Exception as error:
                        self._fail(
                            {
                                "request": request.name,
                                "structure": request.name,
                                "side": "request_output",
                                "invocation": 0,
                                "reason": "alignment_error",
                                "error": str(error),
                            }
                        )
                    self._compare_tree(
                        reference_outputs,
                        aligned_outputs,
                        request_name=request.name,
                        structure_name=request.name,
                        side="request_output",
                        invocation=0,
                    )
                self._record_result()
                execution_state.commit()
        finally:
            self.active_capture_count = 0
            for session in reversed(sessions):
                session.close()

    def post_run(self) -> None:
        if not self._check_enabled:
            for processor in self.processors:
                processor.post_run()
            self._record_result()
            return

        protocol_pending = set()
        for processor in self.processors:
            for target_name in processor.get_pending_lossless_check_targets():
                matched_patterns = self._matching_patterns(target_name)
                if matched_patterns:
                    protocol_pending.add(target_name)
                    self._matched_targets.add(target_name)
                    self._matched_patterns.update(matched_patterns)
        unmatched_patterns = [pattern for pattern in self.config.patterns if pattern not in self._matched_patterns]
        self.result["matched_targets"] = sorted(self._matched_targets)
        self.result["unmatched_patterns"] = unmatched_patterns
        if unmatched_patterns:
            get_logger().warning(
                "Lossless check patterns did not match any declared target: %s",
                unmatched_patterns,
            )
        known_structures = {name for name, _module in self.model.named_modules()}
        missing_targets = {
            target
            for target in protocol_pending
            if target not in self._declared_targets and target not in known_structures
        }
        skipped_targets = (protocol_pending - missing_targets) | self._unobserved_targets
        self.result["missing_targets"] = sorted(missing_targets)
        self.result["skipped_targets"] = sorted(skipped_targets)
        if skipped_targets:
            get_logger().warning(
                "Lossless check skipped targets not observed in adapter-generated requests: %s",
                sorted(skipped_targets),
            )
        if missing_targets:
            self._fail(
                {
                    "request": "post_run",
                    "structure": min(missing_targets),
                    "side": "coverage",
                    "invocation": None,
                    "reason": "structure_not_found",
                    "missing_targets": sorted(missing_targets),
                }
            )
        for processor in self.processors:
            processor.post_run()
        if skipped_targets and self.result["passed"]:
            self.result.update(
                {
                    "passed": None,
                    "skipped": True,
                    "skip_reason": "target_not_observed",
                }
            )
        self.result["checked_targets"] = sorted(self._executed_targets)
        self.result["total_checks"] = len(self.result["checks"])
        self._record_result()

    @staticmethod
    def _merge_targets(
        sessions: Sequence[LosslessCheckSession],
    ) -> List[LosslessCheckTarget]:
        targets = []
        seen = set()
        for session in sessions:
            for target in session.targets:
                key = (target.name, id(target.module))
                if key not in seen:
                    targets.append(target)
                    seen.add(key)
        return targets

    def _matching_patterns(self, target_name: str) -> Tuple[str, ...]:
        return tuple(pattern for pattern in self.config.patterns if fnmatchcase(target_name, pattern))

    @staticmethod
    def _run_forward(request: BatchProcessRequest) -> None:
        outputs = []
        with torch.no_grad():
            for args, kwargs in request.datas or []:
                if args or kwargs:
                    outputs.append(request.module(*args, **kwargs))
        request.outputs = outputs

    def _compare_records(
        self,
        targets,
        sessions,
        reference_records,
        processed_records,
        reference_order,
        processed_order,
    ):
        if reference_order != processed_order:
            self._fail(
                {
                    "request": reference_order[0][0] if reference_order else "",
                    "structure": "request_invocation_order",
                    "side": "structure",
                    "reason": "invocation_order_mismatch",
                    "reference_order": list(reference_order),
                    "processed_order": list(processed_order),
                }
            )

        targets_by_name = {target.name: target for target in targets}
        for target in targets:
            references = reference_records.get(target.name, [])
            processed = processed_records.get(target.name, [])
            if not references and not processed:
                continue
            if len(references) != len(processed):
                self._fail(
                    {
                        "request": references[0].request_name if references else "",
                        "structure": target.name,
                        "side": "structure",
                        "reason": "invocation_count_mismatch",
                        "reference_count": len(references),
                        "processed_count": len(processed),
                    }
                )

        for target_name, invocation in reference_order:
            target = targets_by_name[target_name]
            self._executed_targets.add(target.name)
            reference = reference_records[target_name][invocation]
            processed_record = processed_records[target_name][invocation]
            try:
                for session in reversed(sessions):
                    reference, processed_record = session.align_structure_io(
                        target,
                        reference,
                        processed_record,
                    )
            except Exception as error:
                self._fail(
                    {
                        "request": reference.request_name,
                        "structure": target.name,
                        "side": "structure",
                        "invocation": reference.invocation,
                        "reason": "alignment_error",
                        "error": str(error),
                    }
                )
            if target.check_input:
                self._compare_tree(
                    (reference.args, reference.kwargs),
                    (processed_record.args, processed_record.kwargs),
                    request_name=reference.request_name,
                    structure_name=target.name,
                    side="input",
                    invocation=reference.invocation,
                )
            if target.check_output:
                self._compare_tree(
                    reference.output,
                    processed_record.output,
                    request_name=reference.request_name,
                    structure_name=target.name,
                    side="output",
                    invocation=reference.invocation,
                )

    def _compare_tree(self, reference, processed, *, request_name, structure_name, side, invocation):
        reference_leaves = dict(_flatten_tree(reference))
        processed_leaves = dict(_flatten_tree(processed))
        if reference_leaves.keys() != processed_leaves.keys():
            self._fail(
                {
                    "request": request_name,
                    "structure": structure_name,
                    "side": side,
                    "invocation": invocation,
                    "reason": "structure_mismatch",
                }
            )
        for path, reference_value in reference_leaves.items():
            processed_value = processed_leaves[path]
            reference_is_tensor = isinstance(reference_value, torch.Tensor)
            processed_is_tensor = isinstance(processed_value, torch.Tensor)
            if not reference_is_tensor and not processed_is_tensor:
                continue
            common = {
                "request": request_name,
                "structure": structure_name,
                "side": side,
                "invocation": invocation,
                "path": path,
            }
            if reference_is_tensor != processed_is_tensor:
                self._fail(
                    {
                        **common,
                        "reason": "tensor_type_mismatch",
                        "reference_type": type(reference_value).__name__,
                        "processed_type": type(processed_value).__name__,
                    }
                )
            if reference_value.shape != processed_value.shape:
                self._fail(
                    {
                        **common,
                        "reason": "shape_mismatch",
                        "reference_shape": list(reference_value.shape),
                        "processed_shape": list(processed_value.shape),
                    }
                )
            if reference_value.device != processed_value.device:
                self._fail(
                    {
                        **common,
                        "reason": "device_mismatch",
                        "reference_device": str(reference_value.device),
                        "processed_device": str(processed_value.device),
                    }
                )
            if reference_value.dtype != processed_value.dtype:
                self._fail(
                    {
                        **common,
                        "reason": "dtype_mismatch",
                        "reference_dtype": str(reference_value.dtype),
                        "processed_dtype": str(processed_value.dtype),
                    }
                )
            reference_is_float = reference_value.is_floating_point()
            if not reference_is_float:
                continue
            reference_float = reference_value.float()
            processed_float = processed_value.float()
            reference_finite = bool(torch.isfinite(reference_float).all())
            processed_finite = bool(torch.isfinite(processed_float).all())
            if not reference_finite or not processed_finite:
                self._fail(
                    {
                        "request": request_name,
                        "structure": structure_name,
                        "side": side,
                        "invocation": invocation,
                        "path": path,
                        "reason": "non_finite_value",
                        "reference_finite": reference_finite,
                        "processed_finite": processed_finite,
                        "shape": list(reference_value.shape),
                        "reference_dtype": str(reference_value.dtype),
                        "processed_dtype": str(processed_value.dtype),
                    }
                )
            max_abs_diff = _max_abs_diff(reference_float, processed_float)
            max_relative_diff = _max_relative_diff(reference_float, processed_float)
            distribution_metrics = _distribution_metrics(reference_float, processed_float)
            atol, rtol = _infer_tolerance(reference_value, processed_value)
            max_abs_threshold, normalized_rmse_threshold = _infer_distribution_tolerance(
                reference_value,
                processed_value,
            )
            elementwise_allclose = bool(torch.allclose(reference_float, processed_float, atol=atol, rtol=rtol))
            distribution_passed = (
                max_abs_diff <= max_abs_threshold
                and distribution_metrics["normalized_rmse"] <= normalized_rmse_threshold
            )
            passed = elementwise_allclose or distribution_passed
            if elementwise_allclose:
                comparison_mode = "elementwise_allclose"
            elif distribution_passed:
                comparison_mode = "distribution"
            else:
                comparison_mode = "failed"
            check = {
                "processor": ",".join(self.processor_names),
                "request": request_name,
                "structure": structure_name,
                "side": side,
                "invocation": invocation,
                "path": path,
                "metric_name": "max_abs_diff",
                "metric_value": max_abs_diff,
                "max_relative_diff": max_relative_diff,
                **distribution_metrics,
                "threshold": {
                    "atol": atol,
                    "rtol": rtol,
                    "max_abs_diff": max_abs_threshold,
                    "normalized_rmse": normalized_rmse_threshold,
                },
                "atol": atol,
                "rtol": rtol,
                "elementwise_allclose": elementwise_allclose,
                "distribution_passed": distribution_passed,
                "comparison_mode": comparison_mode,
                "shape": list(reference_value.shape),
                "dtype": str(reference_value.dtype),
                "reference_dtype": str(reference_value.dtype),
                "processed_dtype": str(processed_value.dtype),
                "passed": bool(passed),
            }
            self.result["checks"].append(check)
            if not passed:
                anomaly = {**check, "reason": "value_mismatch"}
                self._fail(anomaly)

    def _new_result(self) -> dict:
        return {
            "passed": True,
            "skipped": False,
            "skip_reason": None,
            "checks": [],
            "anomalies": [],
            "missing_targets": [],
            "skipped_targets": [],
            "patterns": list(self.config.patterns),
            "matched_targets": [],
            "checked_targets": [],
            "unmatched_patterns": [],
            "total_checks": 0,
        }

    def _record_failure(self, anomaly: dict) -> None:
        anomaly.setdefault("processor", ",".join(self.processor_names))
        self.result["anomalies"].append(anomaly)
        self.result["passed"] = False
        self._record_result()
        get_logger().error(
            "Lossless check failed processor=%s request=%s structure=%s side=%s "
            "invocation=%s reason=%s metric_name=%s metric_value=%s threshold=%s "
            "max_relative_diff=%s normalized_rmse=%s",
            anomaly.get("processor"),
            anomaly.get("request"),
            anomaly.get("structure"),
            anomaly.get("side"),
            anomaly.get("invocation"),
            anomaly.get("reason"),
            anomaly.get("metric_name"),
            anomaly.get("metric_value"),
            anomaly.get("threshold"),
            anomaly.get("max_relative_diff"),
            anomaly.get("normalized_rmse"),
        )

    def _fail(self, anomaly: dict) -> None:
        self._record_failure(anomaly)
        message = (
            "Lossless check failed at "
            f"{anomaly.get('structure')} side={anomaly.get('side')} reason={anomaly.get('reason')}"
        )
        raise UnexpectedError(message)

    def _record_result(self) -> None:
        from msmodelslim.core.context import get_current_context

        ctx = get_current_context()
        if ctx is None:
            return
        namespace = operator.getitem(ctx, "lossless_check")
        namespace.state["result"] = self.result


def _flatten_tree(value: Any, path: str = "root"):
    if isinstance(value, tuple):
        for index, item in enumerate(value):
            yield from _flatten_tree(item, f"{path}[{index}]")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _flatten_tree(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _flatten_tree(value[key], f"{path}.{key}")
    else:
        yield path, value


def _infer_tolerance(reference: torch.Tensor, processed: torch.Tensor):
    eps = max(torch.finfo(reference.dtype).eps, torch.finfo(processed.dtype).eps)
    reference_scale = reference.detach().abs().max().item() if reference.numel() else 1.0
    processed_scale = processed.detach().abs().max().item() if processed.numel() else 1.0
    scale = max(1.0, reference_scale, processed_scale)
    return max(1e-6, 4 * eps * scale), max(1e-5, 4 * eps)


def _infer_distribution_tolerance(reference: torch.Tensor, processed: torch.Tensor):
    eps = max(torch.finfo(reference.dtype).eps, torch.finfo(processed.dtype).eps)
    reference_scale = reference.detach().abs().max().item() if reference.numel() else 1.0
    processed_scale = processed.detach().abs().max().item() if processed.numel() else 1.0
    scale = max(1.0, reference_scale, processed_scale)
    if eps <= torch.finfo(torch.float32).eps:
        max_abs_factor = 128
        normalized_rmse_factor = 64
    else:
        max_abs_factor = 8
        normalized_rmse_factor = 8
    max_abs_threshold = max(4e-6, max_abs_factor * eps * scale)
    normalized_rmse_threshold = max(4e-6, normalized_rmse_factor * eps)
    return max_abs_threshold, normalized_rmse_threshold


def _max_abs_diff(reference: torch.Tensor, processed: torch.Tensor) -> float:
    if reference.numel() == 0:
        return 0.0
    return torch.max(torch.abs(reference - processed)).item()


def _max_relative_diff(reference: torch.Tensor, processed: torch.Tensor) -> float:
    if reference.numel() == 0:
        return 0.0
    denominator = torch.maximum(reference.abs(), processed.abs()).clamp_min(torch.finfo(reference.dtype).tiny)
    return torch.max(torch.abs(reference - processed) / denominator).item()


def _distribution_metrics(reference: torch.Tensor, processed: torch.Tensor) -> dict:
    if reference.numel() == 0:
        return {
            "mean_abs_diff": 0.0,
            "rmse": 0.0,
            "reference_rms": 0.0,
            "processed_rms": 0.0,
            "normalized_rmse": 0.0,
        }
    difference = reference - processed
    mean_abs_diff = difference.abs().mean().item()
    rmse = difference.square().mean().sqrt().item()
    reference_rms = reference.square().mean().sqrt().item()
    processed_rms = processed.square().mean().sqrt().item()
    denominator = max(reference_rms, processed_rms, torch.finfo(reference.dtype).tiny)
    return {
        "mean_abs_diff": mean_abs_diff,
        "rmse": rmse,
        "reference_rms": reference_rms,
        "processed_rms": processed_rms,
        "normalized_rmse": rmse / denominator,
    }
