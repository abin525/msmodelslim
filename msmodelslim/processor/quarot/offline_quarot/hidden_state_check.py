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

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import torch
from torch import nn

from msmodelslim.utils.logging import get_logger
from .quarot_interface import RotSide, RotateCommand


TensorCalls = Union[torch.Tensor, Sequence[torch.Tensor]]
OutputNormalizer = Callable[[str, torch.Tensor], torch.Tensor]
MetadataProvider = Callable[[str], Dict[str, Any]]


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

    return {
        "passed": len(anomalies) == 0,
        "checked": len(checks),
        "checked_targets": checked_targets,
        "atol": atol,
        "rtol": rtol,
        "anomalies": anomalies,
        "checks": checks,
    }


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


def infer_hidden_state_tolerance(hidden_states: Mapping[str, TensorCalls]) -> float:
    tolerance = 1e-5
    for value in hidden_states.values():
        for tensor in _as_tensor_calls(value):
            if tensor.is_floating_point():
                tolerance = max(tolerance, 2 * torch.finfo(tensor.dtype).eps)
    return tolerance


def infer_model_tolerance(model: nn.Module) -> float:
    tolerance = 1e-5
    for parameter in model.parameters():
        if parameter.is_floating_point():
            tolerance = max(tolerance, 2 * torch.finfo(parameter.dtype).eps)
    return tolerance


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


def _max_abs_diff(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() == 0:
        return 0.0
    return torch.max(torch.abs(left - right)).item()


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
