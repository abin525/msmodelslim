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
from typing import Annotated, Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Union

import torch
from pydantic import AfterValidator, Field, field_validator
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.exception import SchemaValidateError, UnexpectedError, UnsupportedError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.validation.pydantic import validate_str_length
from .quarot import QuaRotProcessor, QuaRotProcessorConfig
from .quarot_interface import QuaRotInterface, RotSide, RotateCommand, get_rotate_command


SELF_CHECK_CONTEXT_NAMESPACE = "quarot_self_check"
TensorCalls = Union[torch.Tensor, Sequence[torch.Tensor]]
TargetName = Annotated[str, AfterValidator(validate_str_length())]
OutputNormalizer = Callable[[str, torch.Tensor], torch.Tensor]
MetadataProvider = Callable[[str], Dict[str, Any]]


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


def inverse_rotate_hidden_state(hidden_state: torch.Tensor, rot: Any, side: RotSide) -> torch.Tensor:
    """Recover a tensor from the coordinate transform represented by one rotate command."""
    rot_tensor = _build_rotation_tensor(rot, hidden_state)
    rotation_dim = _rotation_input_dim(rot_tensor, side)
    if hidden_state.shape[-1] != rotation_dim:
        if hidden_state.shape[-1] % rotation_dim != 0:
            raise ValueError(f"hidden dim {hidden_state.shape[-1]} does not match rotation dim {rotation_dim}")
        repeat_count = hidden_state.shape[-1] // rotation_dim
        rot_tensor = torch.block_diag(*([rot_tensor] * repeat_count))

    if side == RotSide.RIGHT:
        return hidden_state.matmul(rot_tensor)
    return hidden_state.matmul(rot_tensor.transpose(-1, -2))


def compare_hidden_states(
    reference_hidden_states: Mapping[str, TensorCalls],
    processed_hidden_states: Mapping[str, TensorCalls],
    *,
    expected_targets: Optional[Sequence[str]] = None,
    output_normalizer: Optional[OutputNormalizer] = None,
    metadata_provider: Optional[MetadataProvider] = None,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> Dict[str, Any]:
    """Compare repeated hidden-state calls with an optional algorithm-specific normalizer."""
    targets = list(expected_targets) if expected_targets is not None else list(reference_hidden_states)
    checks = []
    anomalies = []
    checked_targets = 0

    for target in targets:
        reference_calls = _as_tensor_calls(reference_hidden_states.get(target))
        processed_calls = _as_tensor_calls(processed_hidden_states.get(target))
        if not reference_calls:
            anomalies.append({"target": target, "reason": "missing_reference_hidden_state"})
            continue
        if not processed_calls:
            anomalies.append({"target": target, "reason": "missing_processed_hidden_state"})
            continue
        if len(reference_calls) != len(processed_calls):
            anomalies.append(
                {
                    "target": target,
                    "reason": "invocation_count_mismatch",
                    "reference_count": len(reference_calls),
                    "processed_count": len(processed_calls),
                }
            )
            continue

        target_had_check = False
        for invocation, (reference, processed) in enumerate(zip(reference_calls, processed_calls)):
            try:
                recovered = output_normalizer(target, processed) if output_normalizer is not None else processed
                if not isinstance(recovered, torch.Tensor):
                    raise TypeError("output_normalizer must return a tensor")
            except (RuntimeError, TypeError, ValueError) as error:
                anomalies.append(
                    {
                        "target": target,
                        "invocation": invocation,
                        "reason": "output_normalization_error",
                        "detail": str(error),
                    }
                )
                continue

            if recovered.shape != reference.shape:
                anomalies.append(
                    {
                        "target": target,
                        "invocation": invocation,
                        "reason": "shape_mismatch",
                        "reference_shape": list(reference.shape),
                        "rotated_shape": list(recovered.shape),
                    }
                )
                continue

            reference_for_compare = _to_compare_dtype(reference)
            recovered_for_compare = _to_compare_dtype(recovered)
            max_abs_diff = _max_abs_diff(reference_for_compare, recovered_for_compare)
            passed = torch.allclose(recovered_for_compare, reference_for_compare, atol=atol, rtol=rtol)
            check = {
                "target": target,
                "invocation": invocation,
                "max_abs_diff": max_abs_diff,
                "passed": bool(passed),
            }
            if metadata_provider is not None:
                check.update(metadata_provider(target))
            checks.append(check)
            target_had_check = True
            if not passed:
                anomalies.append(
                    {
                        "target": target,
                        "invocation": invocation,
                        "reason": "hidden_state_mismatch",
                        "max_abs_diff": max_abs_diff,
                    }
                )

        if target_had_check:
            checked_targets += 1

    result = {
        "passed": len(anomalies) == 0,
        "checked": len(checks),
        "checked_targets": checked_targets,
        "atol": atol,
        "rtol": rtol,
        "anomalies": anomalies,
        "checks": checks,
    }
    return result


def check_quarot_hidden_states(
    reference_hidden_states: Mapping[str, TensorCalls],
    rotated_hidden_states: Mapping[str, TensorCalls],
    commands: Iterable[RotateCommand],
    *,
    expected_targets: Optional[Sequence[str]] = None,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> Dict[str, Any]:
    """Compare linear outputs, undoing only LEFT rotations that alter output coordinates."""
    command_map = _build_command_map(commands)

    def normalize_output(target: str, hidden_state: torch.Tensor) -> torch.Tensor:
        target_commands = command_map.get(target, [])
        left_commands = [command for command in target_commands if command.side == RotSide.LEFT]
        return _inverse_left_rotations(hidden_state, left_commands)

    def rotation_metadata(target: str) -> Dict[str, Any]:
        return {"side": _command_sides(command_map.get(target, []))}

    result = compare_hidden_states(
        reference_hidden_states,
        rotated_hidden_states,
        expected_targets=expected_targets,
        output_normalizer=normalize_output,
        metadata_provider=rotation_metadata,
        atol=atol,
        rtol=rtol,
    )
    _log_hidden_state_check_result(result)
    return result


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
        self.dummy_inputs: Any = None
        self.result: Optional[Dict[str, Any]] = None
        self._missing_targets: List[str] = []
        self._unmatched_patterns: List[str] = []
        self._unexecuted_targets: List[str] = []
        self._effective_atol = 1e-5
        self._effective_rtol = 1e-5
        self._summary: Dict[str, Any] = {"total": 0, "left": 0, "right": 0, "targets": []}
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
        self.target_names = _resolve_linear_targets(self.model, self.config.compare_targets)
        self._unmatched_patterns = _find_unmatched_patterns(self.model, self.config.compare_targets)

        self._record_context(self._summary)
        if self._unmatched_patterns and self.config.fail_on_missing:
            raise SchemaValidateError(
                f"Missing QuaRot self-check patterns: {self._unmatched_patterns}",
                action="Please check expected_targets, compare_targets, and the model adapter rotate map.",
            )
        if self._unmatched_patterns:
            get_logger().warning("QuaRot self check found unmatched compare patterns: %s", self._unmatched_patterns)
        if not self.target_names:
            raise SchemaValidateError(
                "QuaRot self check did not select any linear layer",
                action="Please check compare_targets and the model structure.",
            )

        self.dummy_inputs = build_dummy_inputs(
            self.model,
            batch_size=self.config.dummy_batch_size,
            sequence_length=self.config.dummy_sequence_length,
        )
        self.reference_hidden_states = collect_linear_hidden_states(
            self.model,
            self.dummy_inputs,
            self.target_names,
            collect_all_calls=True,
            seed=self.config.dummy_seed,
        )
        self._unexecuted_targets = [
            target for target in self.target_names if target not in self.reference_hidden_states
        ]
        explicit_targets = {pattern for pattern in self.config.compare_targets if not _is_glob_pattern(pattern)}
        self.target_names = [
            target
            for target in self.target_names
            if target in self.reference_hidden_states or target in explicit_targets
        ]
        if not self.reference_hidden_states:
            raise SchemaValidateError(
                "QuaRot self check did not execute any selected linear layer",
                action="Please check the generated dummy input and compare_targets.",
            )
        default_tolerance = _infer_hidden_state_tolerance(self.reference_hidden_states)
        self._effective_atol = self.config.atol if self.config.atol is not None else default_tolerance
        self._effective_rtol = self.config.rtol if self.config.rtol is not None else default_tolerance
        self._quarot_processor.pre_run()
        if self._missing_targets:
            get_logger().warning("QuaRot self check found missing rotation targets: %s", self._missing_targets)
        self._record_context(self._summary)

    def preprocess(self, request: BatchProcessRequest) -> None:
        self._quarot_processor.preprocess(request)

    def process(self, request: BatchProcessRequest) -> None:
        self._quarot_processor.process(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        self._quarot_processor.postprocess(request)

    def post_run(self) -> None:
        self._quarot_processor.post_run()
        rotated_hidden_states = collect_linear_hidden_states(
            self.model,
            self.dummy_inputs,
            self.target_names,
            collect_all_calls=True,
            seed=self.config.dummy_seed,
        )
        self.result = check_quarot_hidden_states(
            self.reference_hidden_states,
            rotated_hidden_states,
            self.rotate_commands,
            expected_targets=self.target_names,
            atol=self._effective_atol,
            rtol=self._effective_rtol,
        )
        self._record_result()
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


def _build_quarot_config(config: QuaRotSelfCheckProcessorConfig) -> QuaRotProcessorConfig:
    return QuaRotProcessorConfig(
        online=config.online,
        block_size=config.block_size,
        down_proj_online_layers=config.down_proj_online_layers,
        max_tp_size=config.max_tp_size,
        export_extra_info=config.export_extra_info,
    )


def _serialize_command(command: RotateCommand) -> Dict[str, Any]:
    return {"target": command.target, "side": command.side.value, "rot_shape": _rotation_shape(command.rot)}


def _rotation_shape(rot: Any):
    if isinstance(rot, (list, tuple)):
        return [_rotation_shape(item) for item in rot]
    if hasattr(rot, "shape"):
        return list(rot.shape)
    return None


def _build_command_map(commands: Iterable[RotateCommand]) -> Dict[str, List[RotateCommand]]:
    command_map: Dict[str, List[RotateCommand]] = {}
    for command in commands:
        command_map.setdefault(command.target, []).append(command)
    return command_map


def _inverse_left_rotations(hidden_state: torch.Tensor, commands: Sequence[RotateCommand]) -> torch.Tensor:
    recovered = hidden_state
    for command in reversed(commands):
        recovered = inverse_rotate_hidden_state(recovered, command.rot, RotSide.LEFT)
    return recovered


def _command_sides(commands: Sequence[RotateCommand]):
    sides = [command.side.value for command in commands]
    if not sides:
        return []
    return sides[0] if len(sides) == 1 else sides


def _build_rotation_tensor(rot: Any, hidden_state: torch.Tensor) -> torch.Tensor:
    if isinstance(rot, (list, tuple)):
        tensors = [_as_tensor(item, hidden_state) for item in rot]
        return torch.block_diag(*tensors)
    return _as_tensor(rot, hidden_state)


def _rotation_input_dim(rot: torch.Tensor, side: RotSide) -> int:
    return rot.shape[0] if side == RotSide.RIGHT else rot.shape[1]


def _as_tensor(rot: Any, hidden_state: torch.Tensor) -> torch.Tensor:
    if not isinstance(rot, torch.Tensor):
        rot = torch.as_tensor(rot)
    return rot.to(device=hidden_state.device, dtype=hidden_state.dtype)


def _as_tensor_calls(value: Optional[TensorCalls]) -> List[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, Sequence):
        return [item for item in value if isinstance(item, torch.Tensor)]
    return []


def _to_compare_dtype(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.float() if tensor.is_floating_point() else tensor


def _infer_hidden_state_tolerance(hidden_states: Mapping[str, TensorCalls]) -> float:
    tolerance = 1e-5
    for value in hidden_states.values():
        for tensor in _as_tensor_calls(value):
            if tensor.is_floating_point():
                tolerance = max(tolerance, 2 * torch.finfo(tensor.dtype).eps)
    return tolerance


def _infer_model_tolerance(model: nn.Module) -> float:
    tolerance = 1e-5
    for parameter in model.parameters():
        if parameter.is_floating_point():
            tolerance = max(tolerance, 2 * torch.finfo(parameter.dtype).eps)
    return tolerance


def _max_abs_diff(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() == 0:
        return 0.0
    return torch.max(torch.abs(left - right)).item()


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
    if not patterns:
        return []
    linear_names = [name for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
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


def _find_hidden_input_name(parameters: Mapping[str, inspect.Parameter]) -> Optional[str]:
    if "hidden_states" in parameters:
        return "hidden_states"
    for name, parameter in parameters.items():
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL):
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


def _log_hidden_state_check_result(result: Dict[str, Any]) -> None:
    logger = get_logger()
    for anomaly in result["anomalies"]:
        logger.warning(
            "QuaRot self check anomaly target=%s invocation=%s reason=%s detail=%s",
            anomaly.get("target"),
            anomaly.get("invocation", ""),
            anomaly.get("reason"),
            anomaly.get("max_abs_diff", anomaly.get("detail", "")),
        )
    if result["passed"]:
        logger.info(
            "QuaRot self check passed, checked %s calls from %s linear layers.",
            result["checked"],
            result["checked_targets"],
        )
