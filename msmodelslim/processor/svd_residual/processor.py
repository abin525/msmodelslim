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
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from typing import List, Optional, Literal

from msmodelslim.utils.seed import seed_all
from pydantic import Field, ConfigDict
import torch
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
# from msmodelslim.processor.svd_residual.svd_decomposer import LayerSVDDecomposer
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.logging import get_logger, logger_setter


class SVDResidualProcessorConfig(AutoProcessorConfig):
    type: Literal["svd_res"] = "svd_res"
    rank: int = Field(default=32, gt=0, description="低秩分解的秩")
    include: List[str] = Field(default_factory=lambda: ["*"], description="包含的模块名称")
    exclude: List[str] = Field(default_factory=lambda: [], description="排除的模块名称")

    model_config = ConfigDict(extra="forbid")


def _warning_unmatched_pattern(name: str, config_set: ConfigSet) -> None:
    unmatched_keys = config_set.unmatched_keys()
    unmatched_keys = list(filter(lambda x: x != "*", unmatched_keys))
    if unmatched_keys:
        get_logger().warning(
            f"These {name} patterns are not matched any module, please ensure this is as expected: {unmatched_keys}")


@QABCRegistry.register(dispatch_key=SVDResidualProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.svd_residual")
class SVDResidualProcessor(AutoSessionProcessor):
    def __init__(
            self,
            model: nn.Module,
            config: SVDResidualProcessorConfig,
            adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self.include = ConfigSet(config.include)
        self.exclude = ConfigSet(config.exclude)
        # self.layer_svd_decomposer = LayerSVDDecomposer(self.config, self.include, self.exclude)

    def is_data_free(self) -> bool:
        """只处理低秩分解无需校准集"""
        return True

    def post_run(self) -> None:
        _warning_unmatched_pattern("include", self.include)
        _warning_unmatched_pattern("exclude", self.exclude)

    def process(self, request: BatchProcessRequest) -> None:
        # self.layer_svd_decomposer.decompose(request.name, request.module)
        self.decompose(request.name, request.module)

    def postprocess(self, request: BatchProcessRequest) -> None:
        self.set_hook_ir(request.module)

    def decompose(self, prefix: str, module: nn.Module) -> None:
        """
        核心方法：对指定模块内的Linear层执行SVD分解，并更新权重为残差
        Args:
            prefix: 模块前缀名称
            module: 待分解的模块
        """

        # set seed
        common_seed = 42
        seed_all(seed=common_seed, mode=True)

        # 遍历模块内所有子模块，筛选Linear层处理
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, nn.Linear):
                continue
            if name not in self.include:
                continue
            if name in self.exclude:
                continue

            # ========== 步骤1：提取并预处理权重 ==========
            # 原权重可能为BFloat16/NPU张量，需转到CPU Float32保证SVD兼容性
            raw_weight = submodule.weight
            original_dtype = raw_weight.dtype  # 记录原数据类型
            original_device = raw_weight.device  # 记录原设备

            # 权重预处理：转CPU+Float32（SVD对Float32支持最好）
            # weight_cpu_float = raw_weight.float().cpu()
            weight_cpu_float = raw_weight.float()

            # ========== 步骤2：执行低秩SVD分解 ==========
            rank = self.config.rank
            # 使用svd_lowrank加速（适合大矩阵低秩分解），q指定目标秩（svd_lowrank存在随机性）
            # 返回值：U [out_dim, rank], S [rank], V [in_dim, rank]
            with torch.amp.autocast(device_type=weight_cpu_float.device.type, enabled=False):
                U, S, V = torch.svd_lowrank(weight_cpu_float, q=rank)
            # svd对大矩阵效率低，先用svd_lowrank打通流程
            # U, S, V = torch.svd(weight_cpu_float)
            L1 = U[:, :rank] * S[:rank]
            L2 = V[:, :rank].t()

            # ========== 步骤3：计算重构矩阵和残差 ==========
            # 1. 计算重构矩阵 L1L2 = US @ V^T（与原权重维度一致）
            l1l2_recon = L1 @ L2
            # 2. 将重构矩阵转回原设备和原数据类型，保证计算一致性
            l1l2_recon = l1l2_recon.to(device=original_device, dtype=original_dtype)
            # 3. 计算残差 r = 原始权重 - 重构矩阵
            residual = raw_weight - l1l2_recon
            # 4. 将残差更新回原始weight参数（更新data属性，避免替换Parameter）
            submodule.weight.data = residual

            # ========== 步骤4：恢复L1/L2数据类型和设备 ==========
            # 将分解后的矩阵转回原设备和原数据类型，保证后续推理兼容性
            L1 = L1.to(device=original_device, dtype=original_dtype)
            L2 = L2.to(device=original_device, dtype=original_dtype)

            # ========== 步骤5：注册L1/L2为模块可保存参数 ==========
            if not hasattr(submodule, "L1"):
                submodule.register_parameter("L1", nn.Parameter(L1, requires_grad=False))
            else:
                submodule.L1.data = L1  # 已有参数时直接更新数据

            if not hasattr(submodule, "L2"):
                submodule.register_parameter("L2", nn.Parameter(L2, requires_grad=False))
            else:
                submodule.L2.data = L2  # 已有参数时直接更新数据

    @torch.no_grad()
    def set_hook_ir(self, block: torch.nn.Module) -> None:
        for name, child in list(block.named_children()):
            if isinstance(child, nn.Linear):
                # 仅当同时存在有效 L1、L2 时才注册 hook
                L1 = getattr(child, "L1", None)
                L2 = getattr(child, "L2", None)
                if L1 is None or L2 is None:
                    continue

                hook_ir = qir.SVDResidualHookIR(L1, L2)
                hook_handle = child.register_forward_pre_hook(hook_ir)
                hook_ir.set_hook_handle(hook_handle)

                block._modules[name] = child
            else:
                self.set_hook_ir(child)
