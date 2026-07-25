#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of the License at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from dataclasses import replace
from typing import Any, Dict, Tuple

import torch

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.ir.quarot import OnlineRotationInfo, RotationType
from msmodelslim.processor.lossless.protocol import (
    LosslessCheckTarget,
    StructureIORecord,
)
from msmodelslim.utils.exception import UnsupportedError


class OnlineQuaRotLosslessCheckSession:
    """Request-scoped comparison plan for generic online QuaRot."""

    def __init__(self, processor, request: BatchProcessRequest):
        self.processor = processor
        self.request = request
        self.theoretical_infos = processor._select_lossless_rotation_infos(request)
        self.targets = tuple(_build_target(request, name, info) for name, info in self.theoretical_infos.items())
        self._closed = False

    def restore_request_datas(self, datas: Any) -> Any:
        right_infos = [
            info
            for info in self.theoretical_infos.values()
            if info.rotation_type == RotationType.OFFLINE and (info.rotation_side or "right") == "right"
        ]
        has_input_rotation = any(info.rotation_type == RotationType.INPUT for info in self.theoretical_infos.values())
        if not right_infos or has_input_rotation:
            return datas
        matrix = _require_shared_matrix(right_infos)
        return _map_request_primary_inputs(datas, matrix)

    def process(self, request: BatchProcessRequest) -> None:
        if self._closed:
            raise RuntimeError("Online QuaRot lossless-check session is already closed")
        for full_name in self.theoretical_infos:
            if full_name in self.processor._applied_rotation_targets:
                continue
            execution_info = self.processor.rotation_infos.get(full_name)
            if execution_info is None:
                raise UnsupportedError(f"Online rotation execution info is missing for {full_name}")
            relative_name = _relative_name(full_name, request.name)
            self.processor._apply_rotation(
                relative_name,
                full_name,
                execution_info,
                request,
            )
            self.processor._mark_rotation_applied(full_name)
        request.outputs = None

    def align_structure_io(
        self,
        target: LosslessCheckTarget,
        reference: StructureIORecord,
        processed: StructureIORecord,
    ) -> Tuple[StructureIORecord, StructureIORecord]:
        info = self.theoretical_infos[target.name]
        matrix = info.rotation_matrix
        rotation_type = info.rotation_type

        if rotation_type == RotationType.INPUT:
            args, kwargs = _align_input_tree(
                processed.args,
                processed.kwargs,
                matrix,
            )
            return reference, replace(
                processed,
                args=args,
                kwargs=kwargs,
            )

        if rotation_type in (RotationType.OUTPUT, RotationType.REPLACE):
            return reference, replace(
                processed,
                output=_map_rotation_tree(
                    processed.output,
                    matrix,
                    require_match=True,
                ),
            )

        if rotation_type == RotationType.OFFLINE:
            if (info.rotation_side or "right") == "right":
                args, kwargs = _align_input_tree(
                    processed.args,
                    processed.kwargs,
                    matrix,
                )
                return reference, replace(
                    processed,
                    args=args,
                    kwargs=kwargs,
                )
            return reference, replace(
                processed,
                output=_map_rotation_tree(
                    processed.output,
                    matrix,
                    require_match=True,
                ),
            )

        raise UnsupportedError(f"Unsupported online rotation type for lossless check: {rotation_type}")

    def align_request_outputs(
        self,
        reference: Any,
        processed: Any,
    ) -> Tuple[Any, Any]:
        if len(self.theoretical_infos) != 1:
            return reference, processed
        info = next(iter(self.theoretical_infos.values()))
        if info.rotation_type in (RotationType.OUTPUT, RotationType.REPLACE):
            return reference, _map_rotation_tree(
                processed,
                info.rotation_matrix,
                require_match=True,
            )
        if info.rotation_type == RotationType.OFFLINE and (info.rotation_side or "right") == "left":
            return reference, _map_rotation_tree(
                processed,
                info.rotation_matrix,
                require_match=True,
            )
        return reference, processed

    def close(self) -> None:
        self.theoretical_infos.clear()
        self._closed = True


def clone_rotation_infos(
    infos: Dict[str, OnlineRotationInfo],
) -> Dict[str, OnlineRotationInfo]:
    return {
        name: OnlineRotationInfo(
            rotation_matrix=info.rotation_matrix.detach().clone(),
            rotation_type=info.rotation_type,
            layer_name=info.layer_name,
            rotation_side=info.rotation_side,
        )
        for name, info in infos.items()
    }


def _build_target(
    request: BatchProcessRequest,
    name: str,
    info: OnlineRotationInfo,
) -> LosslessCheckTarget:
    relative_name = _relative_name(name, request.name)
    module = request.module if not relative_name else request.module.get_submodule(relative_name)
    rotation_type = info.rotation_type
    return LosslessCheckTarget(
        name=name,
        path=name,
        decoder=request.name,
        structure_type=module.__class__.__name__,
        check_input=rotation_type != RotationType.OUTPUT,
        check_output=rotation_type != RotationType.INPUT,
    )


def _relative_name(full_name: str, request_name: str) -> str:
    if not request_name:
        return full_name
    if full_name == request_name:
        return ""
    prefix = f"{request_name}."
    if not full_name.startswith(prefix):
        raise UnsupportedError(f"Online rotation target {full_name} is outside request {request_name}")
    return full_name[len(prefix) :]


def _align_input_tree(args, kwargs, matrix):
    aligned_args, args_matches = _map_rotation_tree_with_count(args, matrix)
    aligned_kwargs, kwargs_matches = _map_rotation_tree_with_count(
        kwargs,
        matrix,
    )
    if args_matches + kwargs_matches == 0:
        raise ValueError(
            f"Online rotation input contains no floating tensor matching rotation dimension {matrix.shape[1]}"
        )
    return aligned_args, aligned_kwargs


def _map_rotation_tree(value: Any, matrix: torch.Tensor, require_match=False):
    mapped, matches = _map_rotation_tree_with_count(value, matrix)
    if require_match and matches == 0:
        raise ValueError(
            f"Online rotation value contains no floating tensor matching rotation dimension {matrix.shape[1]}"
        )
    return mapped


def _map_rotation_tree_with_count(value: Any, matrix: torch.Tensor):
    if isinstance(value, torch.Tensor):
        if not value.is_floating_point() or value.shape[-1] != matrix.shape[1]:
            return value, 0
        aligned_matrix = matrix.to(device=value.device, dtype=value.dtype)
        return value.matmul(aligned_matrix), 1
    if isinstance(value, tuple):
        pairs = [_map_rotation_tree_with_count(item, matrix) for item in value]
        return tuple(item for item, _count in pairs), sum(count for _item, count in pairs)
    if isinstance(value, list):
        pairs = [_map_rotation_tree_with_count(item, matrix) for item in value]
        return [item for item, _count in pairs], sum(count for _item, count in pairs)
    if isinstance(value, dict):
        pairs = {key: _map_rotation_tree_with_count(item, matrix) for key, item in value.items()}
        return {key: item for key, (item, _count) in pairs.items()}, sum(count for _item, count in pairs.values())
    return value, 0


def _map_request_primary_inputs(datas: Any, matrix: torch.Tensor):
    mapped = []
    for args, kwargs in datas or []:
        args = list(args)
        transformed = False
        for index, value in enumerate(args):
            mapped_value, count = _map_rotation_tree_with_count(value, matrix)
            if count:
                args[index] = mapped_value
                transformed = True
                break
        if not transformed and "hidden_states" in kwargs:
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = _map_rotation_tree(
                kwargs["hidden_states"],
                matrix,
                require_match=True,
            )
            transformed = True
        if not transformed:
            raise ValueError(
                f"Online right rotation cannot identify request hidden states with dimension {matrix.shape[1]}"
            )
        mapped.append((tuple(args), kwargs))
    return mapped


def _require_shared_matrix(infos):
    matrix = infos[0].rotation_matrix
    if not all(
        info.rotation_matrix.shape == matrix.shape and torch.equal(info.rotation_matrix, matrix) for info in infos[1:]
    ):
        raise UnsupportedError(
            "Online right rotations in one request use different coordinate "
            "matrices; request input restoration is ambiguous"
        )
    return matrix
