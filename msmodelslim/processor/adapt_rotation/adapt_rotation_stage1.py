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
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from collections import defaultdict
from typing import List, Literal, Dict

import functools
import torch
import torch.nn as nn
import torch.distributed as dist
from pydantic import BaseModel, ConfigDict, Field, field_validator

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.context import get_current_context
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.processor.quarot.offline_quarot.quarot_interface import QuaRotInterface
from msmodelslim.processor.quarot.common.quarot_utils import fuse_ln_linear, is_power_of_two
from .interface import AdaptRotationInterface
from .iterative_hadamard_optimization import HadamardOptimizer

LAYER_TYPE_STR_MAX_LEN = 128


class AdaptRotationStage1ProcessorConfig(BaseModel):
    """Internal config for stage1 (BaseModel, not in AutoProcessorConfig registry to avoid union recursion)."""
    model_config = ConfigDict(extra="forbid")
    type: Literal["_adapt_rotation_stage1"] = "_adapt_rotation_stage1"
    steps: int = Field(default=20, ge=1, le=1000, description="迭代优化步数")
    quant_dtype: Literal["int4", "int8"] = Field(
        default="int4",
        description="量化比特数，应与下游量化中激活值量化类型一致（如 w4a4 用 int4，w8a8 用 int8）",
    )
    layer_type: List[str] = Field(
        default_factory=lambda: ["up_proj"],
        min_length=1,
        description="要收集激活的层名子串列表",
    )
    block_size: int = Field(default=-1, description="块大小，-1 表示 hidden_dim")
    max_samples: int = Field(default=2048, ge=1, le=100000, description="每层最大采样数")

    @field_validator('layer_type')
    @classmethod
    def validate_layer_type(cls, v: List[str]) -> List[str]:
        """校验 layer_type：每个元素为非空字符串且长度 <= 128"""
        if not v:
            raise SchemaValidateError("layer_type must not be empty")
        for i, s in enumerate(v):
            if not isinstance(s, str):
                raise SchemaValidateError(f"layer_type[{i}] must be str, got {type(s).__name__}")
            if not s.strip():
                raise SchemaValidateError(f"layer_type[{i}] must not be empty string")
            if len(s) > LAYER_TYPE_STR_MAX_LEN:
                raise SchemaValidateError(f"layer_type[{i}] length must be <= {LAYER_TYPE_STR_MAX_LEN}, got {len(s)}")
        return v

    @field_validator('block_size')
    @classmethod
    def validate_block_size(cls, v: int) -> int:
        """校验 block_size：取值范围为-1或大于0且为2的幂的整数"""
        if v == -1:
            return v
        if v <= 0 or not is_power_of_two(v):
            raise SchemaValidateError(f"block_size must be -1 or a positive power of 2, got {v}")
        return v


@logger_setter(prefix="msmodelslim.processor.adapt_rotation")
class AdaptRotationStage1Processor(AutoSessionProcessor):
    def __init__(
        self,
        model: nn.Module,
        config: AdaptRotationStage1ProcessorConfig,
        adapter: AdaptRotationInterface,
        **kwargs
    ) -> None:
        super().__init__(model)
        self.config = config
        self.model = model
        self.adapter = adapter
        self.act_dict = defaultdict(list)
        self._stat_hooks: list = []
        if not isinstance(adapter, AdaptRotationInterface):
            raise UnsupportedError(
                f'{adapter.__class__.__name__} does not support AdaptRotationInterface',
                action='AdaptRotationStage1Processor depends on AdaptRotationInterface. '
                       'Please provide a valid model adapter which implements AdaptRotationInterface',
            )

    def stat_tensor(self, name, tensor):
        tensor = tensor.detach()
        tensor = tensor.mean(dim=1).cpu()
        self.act_dict[name].append(tensor)

    def support_distributed(self) -> bool:
        return True

    def is_data_free(self) -> bool:
        return False

    def pre_run(self) -> None:
        _, pre_run_fused_ln = self.adapter.get_ln_fuse_map()
        self.rot_matrix = QuaRotInterface.get_rotate_command(
            size=self.adapter.get_hidden_dim(),
            block_size=self.config.block_size,
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
        )
        self._fuse_norm(pre_run_fused_ln)

    def preprocess(self, request: BatchProcessRequest) -> None:
        """注册前向钩子，供 process 阶段前向传播时收集激活。"""
        prefix = request.name
        prefix = f"{prefix}." if prefix != "" else ""

        def stat_input_hook(m, x, y, name):
            if isinstance(x, tuple):
                x = x[0]
            if x.dim() == 2:
                x = x.unsqueeze(1)
            self.stat_tensor(name, x)

        self._stat_hooks = []
        for name, m in request.module.named_modules():
            if isinstance(m, torch.nn.Linear) and any(layer in name for layer in self.config.layer_type):
                self._stat_hooks.append(
                    m.register_forward_hook(
                        functools.partial(stat_input_hook, name=prefix + name)
                    )
                )

    def postprocess(self, request: BatchProcessRequest) -> None:
        """移除本层注册的前向钩子。"""
        if self._stat_hooks:
            for h in self._stat_hooks:
                h.remove()
            self._stat_hooks = []

    def post_run(self) -> None:
        # Single-card or distributed not initialized: use original single-card logic
        if not dist.is_initialized() or dist.get_world_size() == 1:
            self._post_run_single_card()
            return

        # Multi-card path: aggregate activations across ranks, then run Hadamard optimization
        self._post_run_multi_card()

    def _post_run_single_card(self) -> None:
        """Original single-card post_run logic (unchanged behavior)."""
        act_matrix = {}
        for name, tensors in self.act_dict.items():
            all_acts = torch.cat(tensors, dim=0)
            total = all_acts.shape[0]
            if total <= self.config.max_samples:
                act_matrix[name] = all_acts
            else:
                idx = torch.linspace(0, total - 1, steps=self.config.max_samples).long()
                act_matrix[name] = all_acts[idx]

        if not act_matrix:
            raise UnsupportedError(
                "AdaptRotation stage1 collected no activations; act_dict is empty.",
                action="Check layer_type config matches model layer names. "
            )

        optimizer = HadamardOptimizer(
            quant_dtype=self.config.quant_dtype,
            max_samples=self.config.max_samples,
            steps=self.config.steps,
        )
        adapted_matrix = optimizer.optimize(
            act_matrix,
            self.rot_matrix,
            device=torch.device("cpu"),
        )

        ctx = get_current_context()
        if ctx is None:
            raise UnsupportedError(
                "AdaptRotation stage1 requires context to store adapted_matrix for stage2, but get_current_context() returned None.",
                action="Ensure AdaptRotation stage1 runs within quant_service prior stage (ContextManager).",
            )
        ns = ctx["adapt_rotation"]
        adapted_matrix_cpu = adapted_matrix.cpu() if hasattr(adapted_matrix, "cpu") else adapted_matrix
        ns.state["adapted_matrix"] = adapted_matrix_cpu

    def _post_run_multi_card(self) -> None:
        """
        Multi-card post_run: all ranks gather raw activations via all_gather,
        then subsample once globally, rank0 runs Hadamard optimization,
        result broadcast to all ranks.
        """
        import time
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        t0 = time.time()
        get_logger().info(f"[TIMING] Rank {rank}: _post_run_multi_card START")

        # Step 1: Concatenate all local activations per layer (NO local sampling)
        local_act_matrix = {}
        for name, tensors in self.act_dict.items():
            all_acts = torch.cat(tensors, dim=0)
            if all_acts.shape[0] == 0:
                raise UnsupportedError(
                    f"AdaptRotation stage1 collected no activations for layer {name!r}; act_dict is empty.",
                    action="Check layer_type config matches model layer names. "
                )
            local_act_matrix[name] = all_acts

        if not local_act_matrix:
            raise UnsupportedError(
                "AdaptRotation stage1 collected no activations; act_dict is empty.",
                action="Check layer_type config matches model layer names. "
            )

        layer_names = list(local_act_matrix.keys())
        hidden_dim = local_act_matrix[layer_names[0]].shape[1]
        get_logger().info(f"[TIMING] Rank {rank}: Step1 done, local layers={len(layer_names)}, hidden_dim={hidden_dim}, t={time.time()-t0:.1f}s")

        # Step 2: Gather layer names from all ranks so all ranks agree on the
        # same ordered list.  In DP layer-wise parallelism all ranks visit the
        # same layer names; in heterogeneous setups (e.g. some ranks missing a
        # layer) this ensures global alignment.
        all_rank_layer_names = [None] * world_size
        dist.all_gather_object(all_rank_layer_names, layer_names)
        global_layer_names = all_rank_layer_names[0]  # all ranks agree on this order
        get_logger().info(f"[TIMING] Rank {rank}: Step2 done, global_layers={len(global_layer_names)}, t={time.time()-t0:.1f}s")

        # Step 3: Compute per-rank real counts per *global* layer.
        # Ranks that did NOT visit a layer contribute 0 for that slot.
        device = torch.npu.current_device()
        local_counts = [local_act_matrix[name].shape[0] for name in layer_names]
        local_name_to_count = {name: local_counts[i] for i, name in enumerate(layer_names)}
        global_local_counts = [
            local_name_to_count.get(name, 0)
            for name in global_layer_names
        ]

        # all_gather the per-rank counts so every rank knows the real total per layer.
        all_counts_gathered = [
            torch.zeros(len(global_layer_names), dtype=torch.long, device=device)
            for _ in range(world_size)
        ]
        local_counts_tensor = torch.tensor(global_local_counts, dtype=torch.long, device=device)
        dist.all_gather(all_counts_gathered, local_counts_tensor)
        real_counts_per_layer = [c.tolist() for c in all_counts_gathered]  # [rank][layer_idx]
        get_logger().info(f"[TIMING] Rank {rank}: Step3 done, t={time.time()-t0:.1f}s")

        # Step 4: Per-layer all_gather with per-layer max padding.
        # For each global layer i:
        #   - each rank contributes (global_max_i, hidden_dim) via all_gather
        #   - we then take only the real rows from each rank's contribution
        gathered_act_matrix = {}
        t_step4_start = time.time()
        for i, name in enumerate(global_layer_names):
            # global_max for this layer: max count across all ranks
            global_max_i = max(real_counts_per_layer[r][i] for r in range(world_size))

            # Build padded local tensor for this layer: (global_max_i, hidden_dim)
            if name in local_act_matrix:
                mat = local_act_matrix[name].to(device)  # CPU → NPU
                local_cnt = mat.shape[0]
                if local_cnt < global_max_i:
                    padding = torch.zeros(
                        global_max_i - local_cnt, hidden_dim,
                        dtype=mat.dtype, device=device,
                    )
                    local_padded = torch.cat([mat, padding], dim=0)
                else:
                    local_padded = mat
            else:
                # Rank has no data for this layer → all zeros
                local_padded = torch.zeros(global_max_i, hidden_dim, dtype=torch.float32, device=device)

            # all_gather: each rank contributes (global_max_i, hidden_dim)
            gathered = [
                torch.zeros_like(local_padded) for _ in range(world_size)
            ]
            dist.all_gather(gathered, local_padded)

            # Extract real rows from each rank and concatenate
            layer_tensors = []
            for r in range(world_size):
                cnt = real_counts_per_layer[r][i]
                if cnt > 0:
                    layer_tensors.append(gathered[r][:cnt])
            gathered_act_matrix[name] = (
                torch.cat(layer_tensors, dim=0) if layer_tensors
                else torch.zeros(0, hidden_dim, dtype=torch.float32, device=device)
            )
        get_logger().info(f"[TIMING] Rank {rank}: Step4 (all_gather {len(global_layer_names)} layers) done, t={time.time()-t_step4_start:.1f}s, total_t={time.time()-t0:.1f}s")

        # Step 6: Subsample ONCE globally to config.max_samples (before any per-rank sampling)
        for name in global_layer_names:
            mat = gathered_act_matrix[name]
            if mat.shape[0] > self.config.max_samples:
                idx = torch.linspace(0, mat.shape[0] - 1, steps=self.config.max_samples, device=mat.device).long()
                gathered_act_matrix[name] = mat[idx]

        # Step 7: ALL ranks run Hadamard optimization independently on CPU.
        # After Step 4 all ranks have identical gathered_act_matrix (deterministic
        # all_gather), so Hadamard output is identical across ranks.  This eliminates
        # the broadcast bottleneck that caused the >13 min timeout when only rank 0
        # computed Hadamard while ranks 1-3 idled at the broadcast barrier.
        compute_device = torch.device("cpu")
        get_logger().info(f"[TIMING] Rank {rank}: Step7 (Hadamard on all ranks) START, t={time.time()-t0:.1f}s")
        t_hadamard_start = time.time()
        optimizer = HadamardOptimizer(
            quant_dtype=self.config.quant_dtype,
            max_samples=self.config.max_samples,
            steps=self.config.steps,
        )
        adapted_matrix = optimizer.optimize(
            gathered_act_matrix,
            self.rot_matrix,
            device=compute_device,
        )
        get_logger().info(
            f"[TIMING] Rank {rank}: Hadamard DONE, dt={time.time()-t_hadamard_start:.1f}s, t={time.time()-t0:.1f}s"
        )
        adapted_matrix_tensor = adapted_matrix.to(dtype=torch.float32)
        adapted_matrix = adapted_matrix_tensor

        # Step 8: All ranks write identical adapted_matrix to context
        ctx = get_current_context()
        if ctx is None:
            raise UnsupportedError(
                "AdaptRotation stage1 requires context to store adapted_matrix for stage2, "
                "but get_current_context() returned None.",
                action="Ensure AdaptRotation stage1 runs within quant_service prior stage (ContextManager).",
            )
        ns = ctx["adapt_rotation"]
        adapted_matrix_cpu = adapted_matrix.cpu() if hasattr(adapted_matrix, "cpu") else adapted_matrix
        ns.state["adapted_matrix"] = adapted_matrix_cpu

        get_logger().info(
            f"AdaptRotation stage1 multi-card post_run complete: "
            f"world_size={world_size}, rank={rank}, adapted_matrix.shape={adapted_matrix.shape}"
        )

    def _fuse_norm(self, fused_map: Dict[str, str]):
        for key, value in fused_map.items():
            get_logger().debug(f"start to fuse layer norm and linear: {key} and {value}")
            layernorms = []
            if isinstance(key, list) or isinstance(key, tuple):
                for k in key:
                    layernorms.append(self.model.get_submodule(k))
            else:
                layernorms.append(self.model.get_submodule(key))
            linears = []

            if isinstance(value, list) or isinstance(value, tuple):
                for v in value:
                    linears.append(self.model.get_submodule(v))
            else:
                linears.append(self.model.get_submodule(value))
            try:
                fuse_ln_linear(layernorms, linears)
            except UnsupportedError as e:
                raise UnsupportedError(
                    "fuse layer norm and linear error!",
                    action=f"Please check the {key} and {value} size!",
                ) from e
            get_logger().debug(f"successfully fuse layer norm and linear: {key} and {value}")
