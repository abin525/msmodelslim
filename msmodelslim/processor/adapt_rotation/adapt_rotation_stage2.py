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

from typing import List, Literal

import torch
import torch.nn as nn

from msmodelslim.core.context import get_current_context
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.processor.quarot.offline_quarot.quarot_interface import (
    QuaRotInterface,
    RotatePair,
    get_rotate_command,
)
from msmodelslim.processor.quarot.offline_quarot.quarot import QuaRotProcessor, QuaRotProcessorConfig


class AdaptRotationStage2ProcessorConfig(QuaRotProcessorConfig):
    """Stage2 config: same as QuaRotProcessorConfig but type='adapt_rotation' and stage=2."""

    type: Literal["adapt_rotation"] = "adapt_rotation"
    stage: Literal[2] = 2


@QABCRegistry.register(dispatch_key=AdaptRotationStage2ProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.adapt_rotation")
class AdaptRotationStage2Processor(QuaRotProcessor):
    """
    AdaptRotation stage2: equivalent to QuaRotProcessor, but uses optimized rotation matrix
    from stage1 (via context) instead of creating it. Only hidden_size-dim rotations are
    replaced; rot_uv (head_dim) etc. remain as created by adapter.
    """

    def __init__(self, model: nn.Module, config: AdaptRotationStage2ProcessorConfig, adapter: QuaRotInterface, **kwargs) -> None:
        super().__init__(model, config, adapter, **kwargs)

    def _overlay_adapted_matrix(self, rotate_pairs: List[RotatePair], adapted_matrix: torch.Tensor) -> None:
        """
        Overlay adapted_matrix from stage1 onto rotations with matching dimension.
        Only the hidden_size-dimension rotations (e.g. rot) are replaced; rot_uv (head_dim) stays as created.
        """
        target_size = adapted_matrix.shape[0]
        for pair in rotate_pairs:
            for layer_name, rot in list(pair.right_rot.items()):
                if isinstance(rot, (list, tuple)):
                    continue  # e.g. [eye, rot_uv], skip
                if hasattr(rot, 'shape') and rot.shape[0] == target_size:
                    pair.right_rot[layer_name] = adapted_matrix
            for layer_name, rot in list(pair.left_rot.items()):
                if isinstance(rot, (list, tuple)):
                    continue
                if hasattr(rot, 'shape') and rot.shape[0] == target_size:
                    pair.left_rot[layer_name] = adapted_matrix

    def pre_run(self) -> None:
        # Get adapted_matrix from stage1 via context
        ctx = get_current_context()
        adapted_matrix_from_ctx = None
        if ctx is not None:
            ns = ctx.get("adapt_rotation")
            if ns is not None and "adapted_matrix" in ns.state:
                adapted_matrix_from_ctx = ns.state["adapted_matrix"]

        pre_run_fused_ln, self.fused_map = self.adapter.get_ln_fuse_map()
        pre_run_bake_names, self.bake_names = self.adapter.get_bake_names()
        pre_run_pairs, self.rotate_pairs = self.adapter.get_rotate_map(block_size=self.config.block_size)

        # Overlay adapted matrix from context (hidden_size-dim only; rot_uv etc. unchanged)
        if adapted_matrix_from_ctx is not None:
            get_logger().info(
                f"Overlaying stage1 adapted_matrix (shape={adapted_matrix_from_ctx.shape}) onto rotations"
            )
            self._overlay_adapted_matrix(pre_run_pairs, adapted_matrix_from_ctx)
            self._overlay_adapted_matrix(self.rotate_pairs, adapted_matrix_from_ctx)
        else:
            get_logger().info(
                "No adapted_matrix from stage1 context; using adapter default rotations"
            )

        pre_run_commands = get_rotate_command(pre_run_pairs)
        self._fuse_norm(pre_run_fused_ln)
        self._bake_mean(pre_run_bake_names)
        self._rotate(pre_run_commands)
        self.rotate_commands = get_rotate_command(self.rotate_pairs)
        if self.config.online:
            self.online_processor.pre_run()
