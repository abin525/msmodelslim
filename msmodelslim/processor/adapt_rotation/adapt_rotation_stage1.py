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
    model_config = ConfigDict(extra="forbid")
    type: Literal["_adapt_rotation_stage1"] = "_adapt_rotation_stage1"
    steps: int = Field(default=20, ge=1, le=1000)
    quant_dtype: Literal["int4", "int8"] = Field(default="int4")
    layer_type: List[str] = Field(default_factory=lambda: ["up_proj"], min_length=1)
    block_size: int = Field(default=-1)
    max_samples: int = Field(default=2048, ge=1, le=100000)

    @field_validator('layer_type')
    @classmethod
    def validate_layer_type(cls, v):
        if not v:
            raise SchemaValidateError("layer_type must not be empty")
        for i, s in enumerate(v):
            if not isinstance(s, str):
                raise SchemaValidateError(f"layer_type[{i}] must be str")
            if not s.strip():
                raise SchemaValidateError(f"layer_type[{i}] must not be empty")
            if len(s) > LAYER_TYPE_STR_MAX_LEN:
                raise SchemaValidateError(f"layer_type[{i}] too long")
        return v

    @field_validator('block_size')
    @classmethod
    def validate_block_size(cls, v):
        if v == -1:
            return v
        if v <= 0 or not is_power_of_two(v):
            raise SchemaValidateError(f"block_size must be -1 or power of 2")
        return v


@logger_setter(prefix="msmodelslim.processor.adapt_rotation")
class AdaptRotationStage1Processor(AutoSessionProcessor):
    def __init__(self, model, config, adapter, **kwargs):
        super().__init__(model)
        self.config = config
        self.model = model
        self.adapter = adapter
        self.act_dict = defaultdict(list)
        self._stat_hooks = []
        self.dist_helper = None
        if not isinstance(adapter, AdaptRotationInterface):
            raise UnsupportedError(
                f'{adapter.__class__.__name__} does not support AdaptRotationInterface',
                action='Provide a valid model adapter implementing AdaptRotationInterface')

    def stat_tensor(self, name, tensor):
        tensor = tensor.detach().mean(dim=1).cpu()
        self.act_dict[name].append(tensor)

    def support_distributed(self):
        return True

    def is_data_free(self):
        return False

    def pre_run(self):
        _, fused = self.adapter.get_ln_fuse_map()
        self.rot_matrix = QuaRotInterface.get_rotate_command(
            size=self.adapter.get_hidden_dim(),
            block_size=self.config.block_size,
            mode=QuaRotInterface.QuaRotMode.HADAMARD)
        self._fuse_norm(fused)

    def preprocess(self, request):
        self._init_distributed(request)
        prefix = f"{request.name}." if request.name else ""

        def hook(m, x, y, name):
            t = x[0] if isinstance(x, tuple) else x
            if t.dim() == 2:
                t = t.unsqueeze(1)
            self.stat_tensor(name, t)

        self._stat_hooks = []
        for name, m in request.module.named_modules():
            if isinstance(m, nn.Linear) and any(l in name for l in self.config.layer_type):
                self._stat_hooks.append(
                    m.register_forward_hook(functools.partial(hook, name=prefix + name)))

    def postprocess(self, request):
        for h in (self._stat_hooks or []):
            h.remove()
        self._stat_hooks = []
        self._deinit_distributed()

    # ---- distributed helpers --------------------------------------------

    def _init_distributed(self, request):
        if dist.is_initialized():
            self.dist_helper = DistHelper(request.module, prefix=request.name)

    def _deinit_distributed(self):
        self.dist_helper = None

    def _gather_activations_across_ranks(self):
        ws = dist.get_world_size()
        r = dist.get_rank()
        keys = [None] * ws
        dist.all_gather_object(keys, set(self.act_dict.keys()))
        all_keys = set()
        for k in keys:
            all_keys.update(k)
        merged = defaultdict(list)
        for key in sorted(all_keys):
            local = self.act_dict.get(key, [])
            cat = torch.cat(local, dim=0) if local else torch.empty(0, dtype=torch.float32)
            gathered = [None] * ws
            dist.all_gather_object(gathered, cat)
            parts = [t for t in gathered if isinstance(t, torch.Tensor) and t.numel() > 0]
            if parts:
                merged[key] = torch.cat(parts, dim=0)
        self.act_dict = merged

    def post_run(self):
        if dist.is_initialized() and dist.get_world_size() > 1:
            self._gather_activations_across_ranks()

        act_matrix = {}
        for name, tensors in self.act_dict.items():
            if isinstance(tensors, list):
                all_acts = torch.cat(tensors, dim=0)
            else:
                all_acts = tensors
            n = all_acts.shape[0]
            idx = torch.linspace(0, n - 1, steps=min(n, self.config.max_samples)).long()
            act_matrix[name] = all_acts[idx]

        if not act_matrix:
            raise UnsupportedError("stage1 collected no activations",
                                   action="Check layer_type config")

        adapted_matrix = None
        if not dist.is_initialized() or dist.get_rank() == 0:
            opt = HadamardOptimizer(
                quant_dtype=self.config.quant_dtype,
                max_samples=self.config.max_samples,
                steps=self.config.steps)
            adapted_matrix = opt.optimize(act_matrix, self.rot_matrix)

        if dist.is_initialized() and dist.get_world_size() > 1:
            if dist.get_rank() != 0:
                h = self.adapter.get_hidden_dim()
                adapted_matrix = torch.empty(h, h, dtype=torch.float32)
            # NOTE: HCCL backend requires tensor on NPU; broadcast_object_list
            # also internally triggers HCCL under torch_npu transfer_to_npu.
            adapted_matrix = adapted_matrix.npu()
            dist.broadcast(adapted_matrix, src=0)
            adapted_matrix = adapted_matrix.cpu()

        ctx = get_current_context()
        if ctx is None:
            raise UnsupportedError(
                "stage1 requires context for adapted_matrix",
                action="Ensure prior stage runs with ContextManager")
        ctx["adapt_rotation"].state["adapted_matrix"] = (
            adapted_matrix.cpu() if hasattr(adapted_matrix, "cpu") else adapted_matrix)

    def _fuse_norm(self, fused_map):
        for key, value in fused_map.items():
            layernorms = [self.model.get_submodule(k) if not isinstance(k, (list, tuple))
                          else [self.model.get_submodule(x) for x in k] for k in ([key] if isinstance(key, str) else key)]
            linears = [self.model.get_submodule(v) if not isinstance(v, (list, tuple))
                       else [self.model.get_submodule(x) for x in v] for v in ([value] if isinstance(value, str) else value)]
            try:
                fuse_ln_linear(layernorms, linears)
            except UnsupportedError as e:
                raise UnsupportedError("fuse layer norm and linear error") from e
