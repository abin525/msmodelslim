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

import inspect
from fnmatch import fnmatchcase
from operator import getitem
from typing import (
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
)

import torch
from pydantic import AfterValidator, Field, field_validator
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest, ProcessRequest
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.exception import (
    SchemaValidateError,
    UnexpectedError,
    UnsupportedError,
)
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.validation.pydantic import validate_str_length
from .hidden_state_check import (
    TensorCalls,
    _as_tensor_calls,
    check_quarot_hidden_states,
    compare_hidden_states as compare_hidden_states,
    infer_hidden_state_tolerance as _infer_hidden_state_tolerance,
    infer_model_tolerance as _infer_model_tolerance,
    inverse_rotate_hidden_state as inverse_rotate_hidden_state,
)
from .quarot import QuaRotProcessor, QuaRotProcessorConfig
from .quarot_interface import (
    QuaRotInterface,
    RotateCommand,
    get_rotate_command,
)


SELF_CHECK_CONTEXT_NAMESPACE = "quarot_self_check"
TargetName = Annotated[str, AfterValidator(validate_str_length())]


class QuaRotSelfCheckProcessorConfig(QuaRotProcessorConfig):
    """Run the regular offline QuaRot processor with an automatic hidden-state check."""

    type: Literal["quarot_self_check"] = "quarot_self_check"
    expected_targets: List[TargetName] = Field(default_factory=list)
    compare_targets: List[TargetName] = Field(default_factory=list)
    fail_on_missing: bool = False
    fail_on_mismatch: bool = False
    dummy_batch_size: int = 1
    dummy_sequence_length: int = 4
    dummy_seed: int = 1234
    atol: Optional[float] = None
    rtol: Optional[float] = None

    @field_validator("dummy_batch_size", "dummy_sequence_length")
    @classmethod
    def validate_dummy_shape(cls, value):
        if value <= 0:
            raise SchemaValidateError(f"dummy input dimensions must be positive, got {value}")
        return value

    @field_validator("dummy_seed")
    @classmethod
    def validate_dummy_seed(cls, value):
        if value < 0:
            raise SchemaValidateError(f"dummy_seed must be non-negative, got {value}")
        return value

    @field_validator("atol", "rtol")
    @classmethod
    def validate_tolerance(cls, value):
        if value is not None and value < 0:
            raise SchemaValidateError(f"tolerance must be non-negative, got {value}")
        return value


def build_rotation_commands(adapter: QuaRotInterface, block_size: int) -> List[RotateCommand]:
    """Build the complete QuaRot command list without changing model weights."""
    if not isinstance(adapter, QuaRotInterface):
        raise UnsupportedError(
            f"{adapter.__class__.__name__} does not support QuaRot",
            action="Please provide a valid model adapter which implements QuaRotInterface",
        )

    pre_run_pairs, rotate_pairs = adapter.get_rotate_map(block_size=block_size)
    return get_rotate_command(pre_run_pairs) + get_rotate_command(rotate_pairs)


def summarize_rotation_commands(commands: Iterable[RotateCommand]) -> Dict[str, Any]:
    summary = {"total": 0, "left": 0, "right": 0, "targets": []}
    targets = []
    for command in commands:
        summary["total"] += 1
        summary[command.side.value] += 1
        targets.append(command.target)
    summary["targets"] = sorted(set(targets))
    return summary


def build_dummy_inputs(
    model: nn.Module,
    *,
    batch_size: int = 1,
    sequence_length: int = 4,
) -> Any:
    """Build deterministic inputs for common LLM and hidden-state model forward signatures."""
    parameters = inspect.signature(model.forward).parameters
    config = getattr(model, "config", None)
    vocab_size = getattr(config, "vocab_size", None) if config is not None else None
    device, dtype = _infer_input_device_and_dtype(model)

    if "input_ids" in parameters or isinstance(vocab_size, int):
        vocab_size = vocab_size if isinstance(vocab_size, int) and vocab_size > 0 else 128
        token_ids = torch.arange(sequence_length, dtype=torch.long, device=device)
        if vocab_size > 1:
            token_ids = token_ids.remainder(vocab_size - 1) + 1
        else:
            token_ids.zero_()
        dummy_inputs = {"input_ids": token_ids.unsqueeze(0).repeat(batch_size, 1)}
        if "attention_mask" in parameters:
            dummy_inputs["attention_mask"] = torch.ones((batch_size, sequence_length), dtype=torch.long, device=device)
        return dummy_inputs

    input_name = _find_hidden_input_name(parameters)
    hidden_size = getattr(config, "hidden_size", None) if config is not None else None
    if not isinstance(hidden_size, int) or hidden_size <= 0:
        hidden_size = _infer_first_linear_input_size(model)
    if hidden_size is None:
        raise UnsupportedError(
            "Failed to infer dummy input shape for QuaRot self check",
            action="Please expose input_ids/vocab_size or hidden_states/hidden_size on the model.",
        )

    element_count = batch_size * sequence_length * hidden_size
    hidden_states = torch.linspace(-1.0, 1.0, steps=element_count, device=device, dtype=dtype).reshape(
        batch_size, sequence_length, hidden_size
    )
    if input_name is None:
        return hidden_states
    return {input_name: hidden_states}


def collect_linear_hidden_states(
    model: nn.Module,
    dummy_inputs: Any,
    target_names: Optional[Sequence[str]] = None,
    *,
    collect_all_calls: bool = False,
    seed: int = 1234,
) -> Dict[str, TensorCalls]:
    """Run a deterministic model forward and collect selected linear outputs."""
    target_set = set(target_names or [])
    hidden_states: Dict[str, List[torch.Tensor]] = {}
    handles = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            tensor_output = _find_tensor(output)
            if tensor_output is not None:
                hidden_states.setdefault(name, []).append(tensor_output.detach().to("cpu").clone())

        return hook

    for name, module in model.named_modules():
        if not name or not isinstance(module, nn.Linear):
            continue
        if target_set and name not in target_set:
            continue
        handles.append(module.register_forward_hook(make_hook(name)))

    training_states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(seed)
            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.manual_seed_all(seed)
            _run_model_forward(model, dummy_inputs)
    finally:
        for module, was_training in training_states:
            module.training = was_training
        for handle in handles:
            handle.remove()

    if collect_all_calls:
        return hidden_states
    return {name: calls[-1] for name, calls in hidden_states.items() if calls}


def collect_request_linear_hidden_states(
    request: ProcessRequest,
    target_names: Sequence[str],
    *,
    seed: int = 1234,
):
    """Run one forward-pipeline request and collect selected linear outputs."""
    target_set = set(target_names)
    hidden_states: Dict[str, List[torch.Tensor]] = {}
    handles = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            tensor_output = _find_tensor(output)
            if tensor_output is not None:
                hidden_states.setdefault(name, []).append(tensor_output.detach().to("cpu").clone())

        return hook

    for local_name, module in request.module.named_modules():
        target_name = _join_module_name(request.name, local_name)
        if isinstance(module, nn.Linear) and target_name in target_set:
            handles.append(module.register_forward_hook(make_hook(target_name)))

    training_states = [(module, module.training) for module in request.module.modules()]
    try:
        request.module.eval()
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(seed)
            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.manual_seed_all(seed)
            output = request.module(*request.args, **request.kwargs)
    finally:
        for module, was_training in training_states:
            module.training = was_training
        for handle in handles:
            handle.remove()

    return output, hidden_states


def _advance_forward_stream(generator, output) -> Optional[ProcessRequest]:
    try:
        return generator.send(output)
    except StopIteration:
        return None


def _merge_hidden_state_calls(target: Dict[str, TensorCalls], source: Mapping[str, TensorCalls]) -> None:
    for name, values in source.items():
        target.setdefault(name, [])
        target[name].extend(_as_tensor_calls(values))


def _extend_unique(target: List[str], values: Iterable[str]) -> None:
    existing = set(target)
    for value in values:
        if value not in existing:
            target.append(value)
            existing.add(value)


def _join_module_name(prefix: str, local_name: str) -> str:
    if not prefix:
        return local_name
    if not local_name:
        return prefix
    return f"{prefix}.{local_name}"


def _qualified_linear_names(prefix: str, module: nn.Module) -> List[str]:
    return [
        _join_module_name(prefix, local_name)
        for local_name, submodule in module.named_modules()
        if isinstance(submodule, nn.Linear)
    ]


def _select_request_linear_targets(prefix: str, module: nn.Module, patterns: Sequence[str]) -> List[str]:
    linear_names = _qualified_linear_names(prefix, module)
    if not patterns:
        return linear_names
    return [name for name in linear_names if any(fnmatchcase(name, pattern) for pattern in patterns)]


def check_models_hidden_states(
    reference_model: nn.Module,
    rotated_model: nn.Module,
    dummy_inputs: Any,
    commands: Iterable[RotateCommand],
    *,
    compare_targets: Optional[Sequence[str]] = None,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Run two models with the same dummy data and compare selected linear outputs."""
    target_names = _resolve_linear_targets(reference_model, compare_targets)
    reference_hidden_states = collect_linear_hidden_states(
        reference_model, dummy_inputs, target_names, collect_all_calls=True, seed=seed
    )
    rotated_hidden_states = collect_linear_hidden_states(
        rotated_model, dummy_inputs, target_names, collect_all_calls=True, seed=seed
    )
    return check_quarot_hidden_states(
        reference_hidden_states,
        rotated_hidden_states,
        commands,
        expected_targets=target_names,
        atol=atol,
        rtol=rtol,
    )


class _RecordingQuaRotProcessor(QuaRotProcessor):
    """Expose the command plan before the regular processor changes model weights."""

    def __init__(self, model, config, adapter, command_recorder, **kwargs):
        self._command_recorder = command_recorder
        super().__init__(model, config, adapter, **kwargs)

    def _record_debug_info(self, pre_run_pairs, rotate_pairs):
        commands = get_rotate_command(pre_run_pairs) + get_rotate_command(rotate_pairs)
        self._command_recorder(commands)
        super()._record_debug_info(pre_run_pairs, rotate_pairs)


@QABCRegistry.register(dispatch_key=QuaRotSelfCheckProcessorConfig, abc_class=AutoSessionProcessor)
class QuaRotSelfCheckProcessor(AutoSessionProcessor):
    """Wrap the real offline QuaRot processor with before/after model checks."""

    def __init__(
        self,
        model: nn.Module,
        config: QuaRotSelfCheckProcessorConfig,
        adapter: QuaRotInterface,
        **kwargs,
    ) -> None:
        super().__init__(model)
        if not isinstance(adapter, QuaRotInterface):
            raise UnsupportedError(
                f"{adapter.__class__.__name__} does not support QuaRot",
                action="Please provide a valid model adapter which implements QuaRotInterface",
            )
        if config.online:
            raise UnsupportedError(
                "QuaRot self check only supports offline rotation",
                action="Please set online to False when using quarot_self_check.",
            )

        self.config = config
        self.adapter = adapter
        self.rotate_commands: List[RotateCommand] = []
        self.target_names: List[str] = []
        self.reference_hidden_states: Dict[str, TensorCalls] = {}
        self.processed_hidden_states: Dict[str, TensorCalls] = {}
        self.dummy_inputs: Any = None
        self.result: Optional[Dict[str, Any]] = None
        self._missing_targets: List[str] = []
        self._unmatched_patterns: List[str] = []
        self._unexecuted_targets: List[str] = []
        self._effective_atol = 1e-5
        self._effective_rtol = 1e-5
        self._streaming_check = False
        self._discovered_targets: List[str] = []
        self._reference_generator = None
        self._processed_generator = None
        self._reference_request: Optional[ProcessRequest] = None
        self._processed_request: Optional[ProcessRequest] = None
        self._processed_request_deferred = False
        self._processed_pending_output = None
        self._reference_terminal_output = None
        self._processed_terminal_output = None
        self._reference_head_collected = False
        self._quarot_post_run_completed = False
        self._summary: Dict[str, Any] = {
            "total": 0,
            "left": 0,
            "right": 0,
            "targets": [],
        }
        self._quarot_processor = _RecordingQuaRotProcessor(
            model,
            _build_quarot_config(config),
            adapter,
            self._record_command_plan,
            **kwargs,
        )

    def support_distributed(self) -> bool:
        return False

    def is_data_free(self) -> bool:
        return True

    def need_kv_cache(self):
        return self._quarot_processor.need_kv_cache()

    def pre_run(self) -> None:
        self._reset_check_state()
        self.dummy_inputs = build_dummy_inputs(
            self.model,
            batch_size=self.config.dummy_batch_size,
            sequence_length=self.config.dummy_sequence_length,
        )

        self._streaming_check = callable(getattr(self.adapter, "generate_model_forward", None))
        if self._streaming_check:
            self._reference_generator, self._reference_request = self._start_forward_stream()
        else:
            self._prepare_model_wise_reference()

        self._quarot_processor.pre_run()

        if self._streaming_check:
            if self._is_final_layer_request(self._reference_request):
                self._processed_generator = self._create_forward_stream()
                self._processed_request_deferred = True
            else:
                self._processed_generator, self._processed_request = self._start_forward_stream()
        if self._missing_targets:
            get_logger().warning(
                "QuaRot self check found missing rotation targets: %s",
                self._missing_targets,
            )
        self._record_context(self._summary)

    def preprocess(self, request: BatchProcessRequest) -> None:
        if self._streaming_check:
            self._run_streaming_check_step(request)
            return
        self._quarot_processor.preprocess(request)

    def process(self, request: BatchProcessRequest) -> None:
        self._quarot_processor.process(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        self._quarot_processor.postprocess(request)

    def post_run(self) -> None:
        if self._streaming_check and (
            self._reference_request is not None
            or self._processed_request is not None
            or self._processed_request_deferred
        ):
            raise UnexpectedError(
                "QuaRot self-check forward stream did not finish with the runner schedule",
                action="Please check whether generate_model_visit and generate_model_forward use the same order.",
            )

        if self._streaming_check and not self._reference_head_collected:
            self._collect_streaming_output_head(
                self._reference_terminal_output,
                self.reference_hidden_states,
            )

        if not self._quarot_post_run_completed:
            self._quarot_processor.post_run()

        if self._streaming_check:
            self._collect_streaming_output_head(
                self._processed_terminal_output,
                self.processed_hidden_states,
            )

        if not self._streaming_check:
            self.processed_hidden_states = collect_linear_hidden_states(
                self.model,
                self.dummy_inputs,
                self.target_names,
                collect_all_calls=True,
                seed=self.config.dummy_seed,
            )

        self._finalize_result()

    def _reset_check_state(self) -> None:
        self.target_names = []
        self.reference_hidden_states = {}
        self.processed_hidden_states = {}
        self.result = None
        self._missing_targets = []
        self._unmatched_patterns = []
        self._unexecuted_targets = []
        self._discovered_targets = []
        self._reference_generator = None
        self._processed_generator = None
        self._reference_request = None
        self._processed_request = None
        self._processed_request_deferred = False
        self._processed_pending_output = None
        self._reference_terminal_output = None
        self._processed_terminal_output = None
        self._reference_head_collected = False
        self._quarot_post_run_completed = False
        self._summary = {"total": 0, "left": 0, "right": 0, "targets": []}

    def _prepare_model_wise_reference(self) -> None:
        self.target_names = _resolve_linear_targets(self.model, self.config.compare_targets)
        self._discovered_targets = _qualified_linear_names("", self.model)
        self._unmatched_patterns = _find_unmatched_patterns_from_names(
            self._discovered_targets, self.config.compare_targets
        )
        self._record_context(self._summary)
        if self._unmatched_patterns and self.config.fail_on_missing:
            raise SchemaValidateError(
                f"Missing QuaRot self-check patterns: {self._unmatched_patterns}",
                action="Please check expected_targets, compare_targets, and the model adapter rotate map.",
            )
        if self._unmatched_patterns:
            get_logger().warning(
                "QuaRot self check found unmatched compare patterns: %s",
                self._unmatched_patterns,
            )
        if not self.target_names:
            raise SchemaValidateError(
                "QuaRot self check did not select any linear layer",
                action="Please check compare_targets and the model structure.",
            )

        self.reference_hidden_states = collect_linear_hidden_states(
            self.model,
            self.dummy_inputs,
            self.target_names,
            collect_all_calls=True,
            seed=self.config.dummy_seed,
        )
        if not self.reference_hidden_states:
            raise SchemaValidateError(
                "QuaRot self check did not execute any selected linear layer",
                action="Please check the generated dummy input and compare_targets.",
            )

    def _start_forward_stream(self):
        generator = self._create_forward_stream()
        try:
            request = next(generator)
        except StopIteration as error:
            raise SchemaValidateError(
                "QuaRot self check did not receive any model-forward request",
                action="Please check the generated dummy input and model adapter forward pipeline.",
            ) from error
        return generator, request

    def _create_forward_stream(self):
        return self.adapter.generate_model_forward(self.model, self.dummy_inputs)

    def _run_streaming_check_step(self, request: BatchProcessRequest) -> None:
        self._validate_stream_request(request, self._reference_request, "reference")
        if self._processed_request_deferred:
            self._run_deferred_final_streaming_step(request)
            return
        self._validate_stream_request(request, self._processed_request, "processed")

        request_targets = _select_request_linear_targets(
            request.name,
            request.module,
            self.config.compare_targets,
        )
        _extend_unique(
            self._discovered_targets,
            _qualified_linear_names(request.name, request.module),
        )
        _extend_unique(self.target_names, request_targets)

        reference_output, reference_hidden_states = collect_request_linear_hidden_states(
            self._reference_request,
            request_targets,
            seed=self.config.dummy_seed,
        )
        _merge_hidden_state_calls(self.reference_hidden_states, reference_hidden_states)

        self._quarot_processor.preprocess(request)

        processed_output, processed_hidden_states = collect_request_linear_hidden_states(
            self._processed_request,
            request_targets,
            seed=self.config.dummy_seed,
        )
        _merge_hidden_state_calls(self.processed_hidden_states, processed_hidden_states)

        self._reference_terminal_output = reference_output
        self._processed_terminal_output = processed_output
        self._reference_request = _advance_forward_stream(self._reference_generator, reference_output)
        if self._is_final_layer_request(self._reference_request):
            self._processed_request = None
            self._processed_pending_output = processed_output
            self._processed_request_deferred = True
        else:
            self._processed_request = _advance_forward_stream(self._processed_generator, processed_output)

    def _run_deferred_final_streaming_step(self, request: BatchProcessRequest) -> None:
        if not self._is_final_layer_request(self._reference_request):
            raise UnexpectedError(
                "QuaRot self-check deferred stream did not reach the final layer",
                action="Please keep generate_model_visit and generate_model_forward in the same module order.",
            )

        request_targets = _select_request_linear_targets(
            request.name,
            request.module,
            self.config.compare_targets,
        )
        _extend_unique(
            self._discovered_targets,
            _qualified_linear_names(request.name, request.module),
        )
        _extend_unique(self.target_names, request_targets)

        reference_output, reference_hidden_states = collect_request_linear_hidden_states(
            self._reference_request,
            request_targets,
            seed=self.config.dummy_seed,
        )
        _merge_hidden_state_calls(self.reference_hidden_states, reference_hidden_states)
        self._collect_streaming_output_head(
            reference_output,
            self.reference_hidden_states,
        )
        self._reference_head_collected = True

        self._quarot_processor.preprocess(request)
        self._quarot_processor.post_run()
        self._quarot_post_run_completed = True

        self._processed_request = _advance_forward_stream(
            self._processed_generator,
            self._processed_pending_output,
        )
        self._validate_stream_request(request, self._processed_request, "processed")
        processed_output, processed_hidden_states = collect_request_linear_hidden_states(
            self._processed_request,
            request_targets,
            seed=self.config.dummy_seed,
        )
        _merge_hidden_state_calls(self.processed_hidden_states, processed_hidden_states)

        self._reference_terminal_output = reference_output
        self._processed_terminal_output = processed_output
        self._reference_request = _advance_forward_stream(self._reference_generator, reference_output)
        self._processed_request = _advance_forward_stream(self._processed_generator, processed_output)
        self._processed_pending_output = None
        self._processed_request_deferred = False

    def _is_final_layer_request(self, request: Optional[ProcessRequest]) -> bool:
        if request is None:
            return False
        config = getattr(self.adapter, "config", None)
        if config is None:
            config = getattr(self.model, "config", None)
        layer_count = getattr(config, "num_hidden_layers", None)
        return isinstance(layer_count, int) and request.name == (f"model.layers.{layer_count - 1}")

    @staticmethod
    def _validate_stream_request(
        schedule_request: BatchProcessRequest,
        stream_request: Optional[ProcessRequest],
        stream_name: str,
    ) -> None:
        if stream_request is None or stream_request.name != schedule_request.name:
            actual_name = None if stream_request is None else stream_request.name
            raise UnexpectedError(
                f"QuaRot self-check {stream_name} stream expected {actual_name}, "
                f"but runner scheduled {schedule_request.name}",
                action="Please keep generate_model_visit and generate_model_forward in the same module order.",
            )

    def _collect_streaming_output_head(
        self,
        terminal_output: Any,
        hidden_state_store: Dict[str, TensorCalls],
    ) -> None:
        head = getattr(self.model, "lm_head", None)
        hidden_states = _find_tensor(terminal_output)
        if not isinstance(head, nn.Module) or hidden_states is None:
            return

        model_body = getattr(self.model, "model", None)
        norm = getattr(model_body, "norm", None)
        if isinstance(norm, nn.Module):
            norm_training = norm.training
            try:
                norm.eval()
                with torch.no_grad():
                    hidden_states = norm(hidden_states)
            finally:
                norm.training = norm_training

        target_names = _select_request_linear_targets(
            "lm_head",
            head,
            self.config.compare_targets,
        )
        _extend_unique(self._discovered_targets, _qualified_linear_names("lm_head", head))
        _extend_unique(self.target_names, target_names)
        if not target_names:
            return

        _, head_hidden_states = collect_request_linear_hidden_states(
            ProcessRequest("lm_head", head, (hidden_states,), {}),
            target_names,
            seed=self.config.dummy_seed,
        )
        _merge_hidden_state_calls(hidden_state_store, head_hidden_states)

    def _finalize_result(self) -> None:
        if self._streaming_check:
            self._unmatched_patterns = _find_unmatched_patterns_from_names(
                self._discovered_targets,
                self.config.compare_targets,
            )
        if not self.target_names:
            raise SchemaValidateError(
                "QuaRot self check did not select any linear layer",
                action="Please check compare_targets and the model forward pipeline.",
            )

        self._unexecuted_targets = [
            target
            for target in self.target_names
            if target not in self.reference_hidden_states or target not in self.processed_hidden_states
        ]
        default_tolerance = _infer_hidden_state_tolerance(self.reference_hidden_states)
        self._effective_atol = self.config.atol if self.config.atol is not None else default_tolerance
        self._effective_rtol = self.config.rtol if self.config.rtol is not None else default_tolerance

        self.result = check_quarot_hidden_states(
            self.reference_hidden_states,
            self.processed_hidden_states,
            self.rotate_commands,
            expected_targets=self.target_names,
            atol=self._effective_atol,
            rtol=self._effective_rtol,
        )
        existing_anomaly_targets = {anomaly.get("target") for anomaly in self.result["anomalies"]}
        for pattern in self._unmatched_patterns:
            if pattern not in existing_anomaly_targets:
                self.result["anomalies"].append({"target": pattern, "reason": "unmatched_compare_pattern"})
        self.result["passed"] = not self.result["anomalies"]
        self.result["selected_targets"] = list(self.target_names)
        self.result["checked_target_names"] = sorted({check["target"] for check in self.result["checks"]})
        self.result["unexecuted_targets"] = list(self._unexecuted_targets)
        self.result["unmatched_patterns"] = list(self._unmatched_patterns)
        self._record_result()
        self._record_context(self._summary)

        if (self._unmatched_patterns or self._unexecuted_targets) and self.config.fail_on_missing:
            raise SchemaValidateError(
                "QuaRot self check did not cover all selected linear layers",
                action="Please adjust compare_targets or provide dummy inputs that execute the selected structures.",
            )
        if not self.result["passed"] and self.config.fail_on_mismatch:
            raise UnexpectedError("QuaRot self check found hidden-state mismatches")

    def check_hidden_states(
        self,
        reference_hidden_states: Mapping[str, TensorCalls],
        rotated_hidden_states: Mapping[str, TensorCalls],
    ) -> Dict[str, Any]:
        if not self.rotate_commands:
            self.rotate_commands = build_rotation_commands(self.adapter, self.config.block_size)
        targets = self.target_names or list(reference_hidden_states)
        default_tolerance = _infer_hidden_state_tolerance(reference_hidden_states)
        atol = self.config.atol if self.config.atol is not None else default_tolerance
        rtol = self.config.rtol if self.config.rtol is not None else default_tolerance
        return check_quarot_hidden_states(
            reference_hidden_states,
            rotated_hidden_states,
            self.rotate_commands,
            expected_targets=targets,
            atol=atol,
            rtol=rtol,
        )

    def check_models_hidden_states(
        self,
        reference_model: nn.Module,
        rotated_model: nn.Module,
        dummy_inputs: Any,
    ) -> Dict[str, Any]:
        if not self.rotate_commands:
            self.rotate_commands = build_rotation_commands(self.adapter, self.config.block_size)
        default_tolerance = _infer_model_tolerance(reference_model)
        atol = self.config.atol if self.config.atol is not None else default_tolerance
        rtol = self.config.rtol if self.config.rtol is not None else default_tolerance
        return check_models_hidden_states(
            reference_model,
            rotated_model,
            dummy_inputs,
            self.rotate_commands,
            compare_targets=self.config.compare_targets,
            atol=atol,
            rtol=rtol,
            seed=self.config.dummy_seed,
        )

    def _record_command_plan(self, commands: List[RotateCommand]) -> None:
        self.rotate_commands = list(commands)
        self._summary = summarize_rotation_commands(self.rotate_commands)
        command_targets = set(self._summary["targets"])
        self._missing_targets = [target for target in self.config.expected_targets if target not in command_targets]
        self._record_context(self._summary)
        if self._missing_targets and self.config.fail_on_missing:
            raise SchemaValidateError(
                f"Missing QuaRot rotation targets: {self._missing_targets}",
                action="Please check expected_targets and the model adapter rotate map.",
            )

    def _record_context(self, summary: Dict[str, Any]) -> None:
        from msmodelslim.core.context import get_current_context

        ctx = get_current_context()
        if ctx is None:
            return
        namespace = getitem(ctx, SELF_CHECK_CONTEXT_NAMESPACE)
        namespace.state["summary"] = summary
        namespace.state["missing_targets"] = self._missing_targets
        namespace.state["unmatched_patterns"] = self._unmatched_patterns
        namespace.state["unexecuted_targets"] = self._unexecuted_targets
        namespace.state["compare_targets"] = self.target_names
        if ctx.is_enable_debug():
            namespace.debug["commands"] = [_serialize_command(command) for command in self.rotate_commands]

    def _record_result(self) -> None:
        from msmodelslim.core.context import get_current_context

        ctx = get_current_context()
        if ctx is None:
            return
        namespace = getitem(ctx, SELF_CHECK_CONTEXT_NAMESPACE)
        namespace.state["result"] = self.result


def _build_quarot_config(
    config: QuaRotSelfCheckProcessorConfig,
) -> QuaRotProcessorConfig:
    return QuaRotProcessorConfig(
        online=config.online,
        block_size=config.block_size,
        down_proj_online_layers=config.down_proj_online_layers,
        max_tp_size=config.max_tp_size,
        export_extra_info=config.export_extra_info,
    )


def _serialize_command(command: RotateCommand) -> Dict[str, Any]:
    return {
        "target": command.target,
        "side": command.side.value,
        "rot_shape": _rotation_shape(command.rot),
    }


def _rotation_shape(rot: Any):
    if isinstance(rot, (list, tuple)):
        return [_rotation_shape(item) for item in rot]
    if hasattr(rot, "shape"):
        return list(rot.shape)
    return None


def _resolve_linear_targets(model: nn.Module, patterns: Optional[Sequence[str]]) -> List[str]:
    linear_names = [name for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
    if not patterns:
        return linear_names

    targets = [name for name in linear_names if any(fnmatchcase(name, pattern) for pattern in patterns)]
    for pattern in patterns:
        if not _is_glob_pattern(pattern) and pattern not in targets:
            targets.append(pattern)
    return targets


def _find_unmatched_patterns(model: nn.Module, patterns: Sequence[str]) -> List[str]:
    linear_names = [name for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
    return _find_unmatched_patterns_from_names(linear_names, patterns)


def _find_unmatched_patterns_from_names(linear_names: Sequence[str], patterns: Sequence[str]) -> List[str]:
    if not patterns:
        return []
    return [pattern for pattern in patterns if not any(fnmatchcase(name, pattern) for name in linear_names)]


def _is_glob_pattern(pattern: str) -> bool:
    return any(character in pattern for character in "*?[")


def _infer_input_device_and_dtype(model: nn.Module):
    for parameter in model.parameters():
        if parameter.device.type == "meta":
            continue
        dtype = parameter.dtype if parameter.is_floating_point() else torch.float32
        return parameter.device, dtype
    return torch.device("cpu"), torch.float32


def _find_hidden_input_name(
    parameters: Mapping[str, inspect.Parameter],
) -> Optional[str]:
    if "hidden_states" in parameters:
        return "hidden_states"
    for name, parameter in parameters.items():
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return None
        if parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
            return name
    return None


def _infer_first_linear_input_size(model: nn.Module) -> Optional[int]:
    for module in model.modules():
        if isinstance(module, nn.Linear):
            return module.in_features
    return None


def _find_tensor(output: Any):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, Mapping):
        for value in output.values():
            tensor = _find_tensor(value)
            if tensor is not None:
                return tensor
    if isinstance(output, (list, tuple)):
        for value in output:
            tensor = _find_tensor(value)
            if tensor is not None:
                return tensor
    return None


def _run_model_forward(model: nn.Module, dummy_inputs: Any):
    if isinstance(dummy_inputs, Mapping):
        return model(**dummy_inputs)
    if isinstance(dummy_inputs, (list, tuple)):
        return model(*dummy_inputs)
    return model(dummy_inputs)
