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
import torch.distributed as dist
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field, field_validator

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.context import get_current_context
from msmodelslim.processor.base import AutoSessionProcessor
from msmodelslim.utils.distributed import DistHelper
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
        self.dist_helper = None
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
        if dist.is_initialized():
            self.dist_helper = DistHelper(request.module, prefix=request.name)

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
        self.dist_helper = None

    def _gather_activations_across_ranks(self) -> None:
        """Gather activations from all ranks in distributed mode.

        Each rank collects activations from its own calibration shard.
        After gathering, every rank has the union of all activations.
        """
        world_size = dist.get_world_size()
        rank = dist.get_rank()

        # 1. Gather the union of layer keys from all ranks
        local_keys = set(self.act_dict.keys())
        all_keys_sets = [None] * world_size
        dist.all_gather_object(all_keys_sets, local_keys)
        all_keys = set()
        for ks in all_keys_sets:
            all_keys.update(ks)
        get_logger().info(
            "AdaptRotation stage1 distributed: rank=%d/%d, local_keys=%d, union_keys=%d",
            rank, world_size, len(local_keys), len(all_keys)
        )

        # 2. For each key, gather tensors from all ranks via CPU all_gather_object
        merged_act_dict = defaultdict(list)
        for key in sorted(all_keys):
            local_tensors = self.act_dict.get(key, [])
            if local_tensors:
                local_cat = torch.cat(local_tensors, dim=0)  # [N_local, D]
            else:
                local_cat = torch.empty(0, dtype=torch.float32)

            # all_gather_object handles variable shapes naturally
            gathered = [None] * world_size
            dist.all_gather_object(gathered, local_cat)

            per_rank_tensors = []
            for t in gathered:
                if isinstance(t, torch.Tensor) and t.numel() > 0:
                    per_rank_tensors.append(t)
            if per_rank_tensors:
                merged_act_dict[key] = torch.cat(per_rank_tensors, dim=0)

        self.act_dict = merged_act_dict
        get_logger().info(
            "AdaptRotation stage1 distributed: gathered activations, total samples=%s",
            {k: v.shape[0] for k, v in self.act_dict.items()}
        )

    def post_run(self) -> None:
        # If distributed, gather activations from all ranks first
        if dist.is_initialized() and dist.get_world_size() > 1:
            self._gather_activations_across_ranks()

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

        # Run optimization only on rank 0 in distributed mode;
        # then broadcast the result to all ranks.
        adapted_matrix = None
        if not dist.is_initialized() or dist.get_rank() == 0:
            optimizer = HadamardOptimizer(
                quant_dtype=self.config.quant_dtype,
                max_samples=self.config.max_samples,
                steps=self.config.steps,
            )
            adapted_matrix = optimizer.optimize(
                act_matrix,
                self.rot_matrix,
            )

        if dist.is_initialized() and dist.get_world_size() > 1:
            adapted_list = [adapted_matrix]
            dist.broadcast_object_list(adapted_list, src=0)
            adapted_matrix = adapted_list[0]
            get_logger().info(
                "AdaptRotation stage1 distributed: broadcast adapted_matrix shape=%s",
                adapted_matrix.shape if adapted_matrix is not None else None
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
