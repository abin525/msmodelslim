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
MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence

import torch
from torch import nn
from pydantic import field_validator

from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import get_logger
from .quarot_interface import QuaRotInterface, RotSide, RotateCommand, get_rotate_command
from ..common.quarot_utils import is_power_of_two


SELF_CHECK_CONTEXT_NAMESPACE = "quarot_self_check"


class QuaRotSelfCheckProcessorConfig(AutoProcessorConfig):
    type: Literal["quarot_self_check"] = "quarot_self_check"
    block_size: int = -1
    expected_targets: List[str] = []
    compare_targets: List[str] = []
    fail_on_missing: bool = False
    atol: float = 1e-5
    rtol: float = 1e-5

    @field_validator('block_size')
    @classmethod
    def validate_block_size(cls, v):
        if v == -1:
            return v
        if v <= 0 or not is_power_of_two(v):
            raise SchemaValidateError(f"block_size must be -1 or a positive power of 2, got {v}")
        return v

    @field_validator('atol', 'rtol')
    @classmethod
    def validate_tolerance(cls, v):
        if v < 0:
            raise SchemaValidateError(f"tolerance must be non-negative, got {v}")
        return v


def build_rotation_commands(adapter: QuaRotInterface, block_size: int) -> List[RotateCommand]:
    """Build the complete QuaRot command list without changing model weights."""
    if not isinstance(adapter, QuaRotInterface):
        raise UnsupportedError(
            f'{adapter.__class__.__name__} does not support QuaRot',
            action='Please provide a valid model adapter which implements QuaRotInterface',
        )

    pre_run_pairs, rotate_pairs = adapter.get_rotate_map(block_size=block_size)
    return get_rotate_command(pre_run_pairs) + get_rotate_command(rotate_pairs)


def summarize_rotation_commands(commands: Iterable[RotateCommand]) -> Dict[str, Any]:
    summary = {
        "total": 0,
        "left": 0,
        "right": 0,
        "targets": [],
    }
    targets = []
    for command in commands:
        summary["total"] += 1
        summary[command.side.value] += 1
        targets.append(command.target)
    summary["targets"] = sorted(set(targets))
    return summary


def inverse_rotate_hidden_state(hidden_state: torch.Tensor, rot: Any, side: RotSide) -> torch.Tensor:
    """Recover a hidden state from an already rotated hidden state."""
    if isinstance(rot, list):
        return _inverse_rotate_split_hidden_state(hidden_state, rot, side)
    return _inverse_rotate_single_hidden_state(hidden_state, rot, side)


def check_quarot_hidden_states(
    reference_hidden_states: Mapping[str, torch.Tensor],
    rotated_hidden_states: Mapping[str, torch.Tensor],
    commands: Iterable[RotateCommand],
    *,
    expected_targets: Optional[Sequence[str]] = None,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> Dict[str, Any]:
    """Compare collected hidden states after reversing the expected QuaRot rotations."""
    command_map = _build_command_map(commands)
    checks = []
    anomalies = []

    targets = list(expected_targets) if expected_targets else list(reference_hidden_states)
    for target in targets:
        target_commands = command_map.get(target, [])
        reference = reference_hidden_states.get(target)
        rotated = rotated_hidden_states.get(target)
        if not target_commands:
            anomalies.append({"target": target, "reason": "missing_rotation"})
            continue
        if reference is None:
            anomalies.append({"target": target, "reason": "missing_reference_hidden_state"})
            continue
        if rotated is None:
            anomalies.append({"target": target, "reason": "missing_rotated_hidden_state"})
            continue

        try:
            recovered = _inverse_rotate_with_commands(rotated, target_commands)
        except (RuntimeError, ValueError) as err:
            anomalies.append({"target": target, "reason": "shape_mismatch", "detail": str(err)})
            continue

        diff = torch.max(torch.abs(recovered - reference)).item()
        passed = torch.allclose(recovered, reference, atol=atol, rtol=rtol)
        check = {
            "target": target,
            "side": _command_sides(target_commands),
            "max_abs_diff": diff,
            "passed": bool(passed),
        }
        checks.append(check)
        if not passed:
            anomalies.append({"target": target, "reason": "hidden_state_mismatch", "max_abs_diff": diff})

    result = {
        "passed": len(anomalies) == 0,
        "checked": len(checks),
        "anomalies": anomalies,
        "checks": checks,
    }
    _log_hidden_state_check_result(result)
    return result


def collect_linear_hidden_states(
    model: nn.Module,
    dummy_inputs: Any,
    target_names: Optional[Sequence[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Run model forward with dummy data and collect outputs of selected linear layers."""
    target_set = set(target_names or [])
    hidden_states = {}
    handles = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            tensor_output = _find_tensor(output)
            if tensor_output is not None:
                hidden_states[name] = tensor_output.detach().clone()

        return hook

    for name, module in model.named_modules():
        if not name or not isinstance(module, nn.Linear):
            continue
        if target_set and name not in target_set:
            continue
        handles.append(module.register_forward_hook(make_hook(name)))

    model_was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            _run_model_forward(model, dummy_inputs)
    finally:
        if model_was_training:
            model.train()
        for handle in handles:
            handle.remove()
    return hidden_states


def check_models_hidden_states(
    reference_model: nn.Module,
    rotated_model: nn.Module,
    dummy_inputs: Any,
    commands: Iterable[RotateCommand],
    *,
    compare_targets: Optional[Sequence[str]] = None,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> Dict[str, Any]:
    """Collect linear outputs with dummy data and compare them with QuaRot inverse rotation."""
    commands = list(commands)
    target_names = list(compare_targets) if compare_targets else [command.target for command in commands]
    reference_hidden_states = collect_linear_hidden_states(reference_model, dummy_inputs, target_names)
    rotated_hidden_states = collect_linear_hidden_states(rotated_model, dummy_inputs, target_names)
    return check_quarot_hidden_states(
        reference_hidden_states,
        rotated_hidden_states,
        commands,
        expected_targets=target_names,
        atol=atol,
        rtol=rtol,
    )


@QABCRegistry.register(dispatch_key=QuaRotSelfCheckProcessorConfig, abc_class=AutoSessionProcessor)
class QuaRotSelfCheckProcessor(AutoSessionProcessor):
    def __init__(
        self,
        model: nn.Module,
        config: QuaRotSelfCheckProcessorConfig,
        adapter: QuaRotInterface,
        **kwargs,
    ) -> None:
        super().__init__(model)
        self.model = model
        self.config = config
        self.adapter = adapter
        self.rotate_commands = []

        if not isinstance(adapter, QuaRotInterface):
            raise UnsupportedError(
                f'{adapter.__class__.__name__} does not support QuaRot',
                action='Please provide a valid model adapter which implements QuaRotInterface',
            )

    def support_distributed(self) -> bool:
        return True

    def is_data_free(self) -> bool:
        return True

    def pre_run(self) -> None:
        self.rotate_commands = build_rotation_commands(self.adapter, self.config.block_size)
        summary = summarize_rotation_commands(self.rotate_commands)
        targets = set(summary["targets"])
        missing_targets = [target for target in self.config.expected_targets if target not in targets]

        self._record_context(summary, missing_targets)
        if missing_targets and self.config.fail_on_missing:
            raise SchemaValidateError(
                f"Missing QuaRot targets: {missing_targets}",
                action="Please check the model adapter get_rotate_map implementation.",
            )
        if missing_targets:
            get_logger().warning("QuaRot self check found missing targets: %s", missing_targets)

    def check_hidden_states(
        self,
        reference_hidden_states: Mapping[str, torch.Tensor],
        rotated_hidden_states: Mapping[str, torch.Tensor],
    ) -> Dict[str, Any]:
        if not self.rotate_commands:
            self.rotate_commands = build_rotation_commands(self.adapter, self.config.block_size)
        return check_quarot_hidden_states(
            reference_hidden_states,
            rotated_hidden_states,
            self.rotate_commands,
            atol=self.config.atol,
            rtol=self.config.rtol,
        )

    def check_models_hidden_states(
        self,
        reference_model: nn.Module,
        rotated_model: nn.Module,
        dummy_inputs: Any,
    ) -> Dict[str, Any]:
        if not self.rotate_commands:
            self.rotate_commands = build_rotation_commands(self.adapter, self.config.block_size)
        return check_models_hidden_states(
            reference_model,
            rotated_model,
            dummy_inputs,
            self.rotate_commands,
            compare_targets=self.config.compare_targets,
            atol=self.config.atol,
            rtol=self.config.rtol,
        )

    def _record_context(self, summary: Dict[str, Any], missing_targets: List[str]) -> None:
        from msmodelslim.core.context import get_current_context

        ctx = get_current_context()
        if ctx is None:
            return

        namespace = ctx[SELF_CHECK_CONTEXT_NAMESPACE]  # pylint: disable=unsubscriptable-object
        namespace.state["summary"] = summary
        namespace.state["missing_targets"] = missing_targets

        if ctx.is_enable_debug():
            namespace.debug["commands"] = [_serialize_command(command) for command in self.rotate_commands]


def _serialize_command(command: RotateCommand) -> Dict[str, Any]:
    return {
        "target": command.target,
        "side": command.side.value,
        "rot_shape": _rotation_shape(command.rot),
    }


def _rotation_shape(rot: Any):
    if isinstance(rot, list):
        return [_rotation_shape(item) for item in rot]
    if hasattr(rot, "shape"):
        return list(rot.shape)
    return None


def _build_command_map(commands: Iterable[RotateCommand]) -> Dict[str, List[RotateCommand]]:
    command_map = {}
    for command in commands:
        command_map.setdefault(command.target, []).append(command)
    return command_map


def _inverse_rotate_with_commands(
    hidden_state: torch.Tensor,
    commands: Sequence[RotateCommand],
) -> torch.Tensor:
    recovered = hidden_state
    for command in reversed(commands):
        recovered = inverse_rotate_hidden_state(recovered, command.rot, command.side)
    return recovered


def _command_sides(commands: Sequence[RotateCommand]):
    sides = [command.side.value for command in commands]
    return sides[0] if len(sides) == 1 else sides


def _inverse_rotate_single_hidden_state(hidden_state: torch.Tensor, rot: Any, side: RotSide) -> torch.Tensor:
    rot_tensor = _as_tensor(rot, hidden_state)
    rotation_dim = _rotation_input_dim(rot_tensor, side)
    if hidden_state.shape[-1] != rotation_dim:
        raise ValueError(f"hidden dim {hidden_state.shape[-1]} does not match rotation dim {rotation_dim}")
    if side == RotSide.RIGHT:
        return hidden_state.matmul(rot_tensor)
    return hidden_state.matmul(rot_tensor.transpose(-1, -2))


def _inverse_rotate_split_hidden_state(hidden_state: torch.Tensor, rotations: List[Any], side: RotSide) -> torch.Tensor:
    split_sizes = [_rotation_input_dim(_as_tensor(rot, hidden_state), side) for rot in rotations]
    if hidden_state.shape[-1] != sum(split_sizes):
        raise ValueError(f"hidden dim {hidden_state.shape[-1]} does not match split rotation dim {sum(split_sizes)}")

    chunks = torch.split(hidden_state, split_sizes, dim=-1)
    recovered_chunks = [_inverse_rotate_single_hidden_state(chunk, rot, side) for chunk, rot in zip(chunks, rotations)]
    return torch.cat(recovered_chunks, dim=-1)


def _rotation_input_dim(rot: torch.Tensor, side: RotSide) -> int:
    return rot.shape[0] if side == RotSide.RIGHT else rot.shape[1]


def _as_tensor(rot: Any, hidden_state: torch.Tensor) -> torch.Tensor:
    if not isinstance(rot, torch.Tensor):
        rot = torch.as_tensor(rot)
    return rot.to(device=hidden_state.device, dtype=hidden_state.dtype)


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
            "QuaRot self check anomaly target=%s reason=%s detail=%s",
            anomaly.get("target"),
            anomaly.get("reason"),
            anomaly.get("max_abs_diff", anomaly.get("detail", "")),
        )
    if result["passed"]:
        logger.info("QuaRot self check passed, checked %s hidden states.", result["checked"])
