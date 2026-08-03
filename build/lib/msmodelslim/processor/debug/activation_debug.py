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
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""
import functools
from typing import Any, Dict, List, Literal, Optional, Set

import torch
from pydantic import Field
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.context import get_current_context
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.utils.logging import get_logger


class ActivationDebugProcessorConfig(AutoProcessorConfig):
    """Configuration for activation distribution debug recording."""

    type: Literal["activation_debug"] = "activation_debug"
    record_layers: List[int] = Field(
        default_factory=list,
        description="Layer indices to record full tensor data (e.g. [3, 6, 9]). "
                    "Other layers only record statistics.",
    )


@QABCRegistry.register(dispatch_key=ActivationDebugProcessorConfig, abc_class=AutoSessionProcessor)
class ActivationDebugProcessor(AutoSessionProcessor):
    """
    在 debug 模式下记录每层量化前后的激活值数据分布。

    自动注入到量化管线中（当 --debug 参数传入时），通过修改 LinearQuantizer
    使其在 forward 时捕获 float/quant 激活值。

    对于 record_layers 中指定的层，保存完整 tensor；
    其余层仅保存 min/max/mean/std/histogram 统计。
    """

    def __init__(
        self,
        model: nn.Module,
        config: ActivationDebugProcessorConfig,
        adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self._record_layer_set: Set[int] = set(config.record_layers)
        self._current_block_idx: int = -1

    def pre_run(self) -> None:
        ctx = get_current_context()
        if ctx is not None and ctx.is_enable_debug():
            debug_ns = ctx["quant_debug"].debug
            if "layer_activations" not in debug_ns:
                debug_ns["layer_activations"] = []
            get_logger().info(
                "ActivationDebugProcessor enabled, recording layers: %s",
                sorted(self._record_layer_set) if self._record_layer_set else "all (stats only)",
            )

    def preprocess(self, request: BatchProcessRequest) -> None:
        """遍历当前 block 中的 LinearQuantizer 模块，启用 debug 记录。"""
        ctx = get_current_context()
        if ctx is None or not ctx.is_enable_debug():
            return

        # 从 request.name 中提取 block 索引 (如 "model.layers.3" → 3)
        self._current_block_idx = self._extract_block_index(request.name)

        for sub_name, sub_module in request.module.named_modules(prefix=request.name):
            self._enable_debug_on_quantizer(sub_name, sub_module)

    def process(self, request: BatchProcessRequest) -> None:
        pass  # 实际的 forward 在 LinearQuantProcessor.process() 中已经完成

    def postprocess(self, request: BatchProcessRequest) -> None:
        """清理 debug 状态。"""
        ctx = get_current_context()
        if ctx is None or not ctx.is_enable_debug():
            return

        for sub_name, sub_module in request.module.named_modules(prefix=request.name):
            self._disable_debug_on_quantizer(sub_name, sub_module)

    def post_run(self) -> None:
        ctx = get_current_context()
        if ctx is None or not ctx.is_enable_debug():
            return

        # 从列表中读取收集的数据
        activations = ctx["quant_debug"].debug.get("layer_activations", [])
        weights = ctx["quant_debug"].debug.get("layer_weights", [])

        # 转换为旧版扁平格式: model_layers_{idx}_{sub}_{weight/act} -> {min, max, mean, std, shape}
        flat_data = {}

        for entry in activations:
            name = entry.get("name", "")
            fd = entry.get("float_distribution", {})
            # name: "model.layers.0.self_attn.q_proj" -> "model_layers_0_self_attn_q_proj_act"
            flat_key = name.replace(".", "_") + "_act"
            flat_data[flat_key] = {
                "min": fd.get("min"),
                "max": fd.get("max"),
                "mean": fd.get("mean"),
                "std": fd.get("std"),
                "shape": [],
            }

        for entry in weights:
            name = entry.get("name", "")
            fd = entry.get("float_distribution", {})
            flat_key = name.replace(".", "_") + "_weight"
            flat_data[flat_key] = {
                "min": fd.get("min"),
                "max": fd.get("max"),
                "mean": fd.get("mean"),
                "std": fd.get("std"),
                "shape": [],
            }

        # 用扁平格式替换 context 中的原始数据
        # 清除原有的列表格式数据
        ctx["quant_debug"].debug.pop("layer_activations", None)
        ctx["quant_debug"].debug.pop("layer_weights", None)
        # 将扁平数据写入 context 的顶层
        for k, v in flat_data.items():
            ctx["quant_debug"].debug[k] = v

        get_logger().info(
            "ActivationDebugProcessor post_run: converted %d activations + %d weights to flat format",
            len(activations), len(weights),
        )

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_block_index(block_name: str) -> int:
        """从 block 名称中提取索引，如 'model.layers.3' → 3。"""
        try:
            parts = block_name.split(".")
            return int(parts[-1])
        except (ValueError, IndexError):
            return -1

    def _enable_debug_on_quantizer(self, name: str, module: nn.Module) -> None:
        """在 LinearQuantizer 上启用 debug 记录。"""
        # 通过类名检测（避免循环导入）
        if module.__class__.__name__ != "LinearQuantizer":
            return

        should_record_tensor = self._current_block_idx in self._record_layer_set
        module._debug_enabled = True
        module._debug_layer_name = name
        module._debug_record_tensor = should_record_tensor

    @staticmethod
    def _disable_debug_on_quantizer(name: str, module: nn.Module) -> None:
        """禁用 LinearQuantizer 上的 debug 记录。"""
        if module.__class__.__name__ != "LinearQuantizer":
            return
        module._debug_enabled = False
        module._debug_layer_name = None
        module._debug_record_tensor = False


# ------------------------------------------------------------------
# 工具函数：计算分布统计
# ------------------------------------------------------------------

def compute_activation_distribution(tensor: torch.Tensor) -> Dict[str, Any]:
    """计算单个激活 tensor 的分布统计。"""
    data = tensor.detach().reshape(-1).float()
    hist = torch.histc(data, bins=10)
    return {
        "min": data.min().item(),
        "max": data.max().item(),
        "mean": data.mean().item(),
        "std": data.std().item(),
        "histogram_bins": 10,
        "histogram_counts": hist.int().tolist(),
    }


def record_activation_in_context(
    layer_name: str,
    float_activation: torch.Tensor,
    quant_activation: torch.Tensor,
    record_full_tensor: bool = False,
) -> None:
    """
    将层的激活值分布记录到 context 中。

    Args:
        layer_name: 层名称
        float_activation: 量化前的浮点激活值
        quant_activation: 量化后的激活值
        record_full_tensor: 是否保存完整 tensor（仅对指定层）
    """
    ctx = get_current_context()
    if ctx is None or not ctx.is_enable_debug():
        get_logger().warning("record_activation_in_context: context is None or debug not enabled")
        return

    float_dist = compute_activation_distribution(float_activation)
    quant_dist = compute_activation_distribution(quant_activation)

    entry: Dict[str, Any] = {
        "name": layer_name,
        "float_distribution": float_dist,
        "quant_distribution": quant_dist,
    }

    if record_full_tensor:
        entry["float_activation"] = float_activation.detach().cpu()
        entry["quant_activation"] = quant_activation.detach().cpu()

    debug_ns = ctx["quant_debug"].debug
    if "layer_activations" not in debug_ns:
        debug_ns["layer_activations"] = []
    debug_ns["layer_activations"].append(entry)

    get_logger().info(
        "Layer %s -- float: min=%.6f max=%.6f mean=%.6f std=%.6f | "
        "quant: min=%.6f max=%.6f mean=%.6f std=%.6f%s",
        layer_name,
        float_dist["min"], float_dist["max"], float_dist["mean"], float_dist["std"],
        quant_dist["min"], quant_dist["max"], quant_dist["mean"], quant_dist["std"],
        " [tensor saved]" if record_full_tensor else "",
    )
