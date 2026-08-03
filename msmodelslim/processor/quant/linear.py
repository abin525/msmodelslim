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
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from typing import List, Optional, Literal

from pydantic import Field, ConfigDict, model_validator
import torch
from torch import distributed as dist
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.linear import LinearQuantizer, LinearQConfig
from msmodelslim.ir.qal.qregistry import QABCRegistry
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.distributed import DistHelper, DistributedTaskScheduler
from msmodelslim.utils.logging import get_logger, logger_setter


class LinearProcessorConfig(AutoProcessorConfig):
    type: Literal["linear_quant"] = "linear_quant"
    qconfig: LinearQConfig = Field(description="量化配置")
    include: List[str] = Field(default_factory=lambda: ["*"], description="包含的模块名称")
    exclude: List[str] = Field(default_factory=lambda: [], description="排除的模块名称")

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode='after')
    def validate_qconfig(self) -> 'LinearProcessorConfig':
        """校验qconfig字段中的量化配置"""
        LinearQuantizer(self.qconfig).validate_config()
        return self


def _extract_layer_index(layer_name: str) -> int:
    """从层名称中提取 block 索引，如 'model.layers.3.self_attn.q_proj' → 3。"""
    try:
        parts = layer_name.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                return int(parts[i + 1])
        return -1
    except (ValueError, IndexError):
        return -1


def _warning_unmatched_pattern(name: str, config_set: ConfigSet) -> None:
    unmatched_keys = config_set.unmatched_keys()
    unmatched_keys = list(filter(lambda x: x != "*", unmatched_keys))
    if unmatched_keys:
        get_logger().warning(
            f"These {name} patterns are not matched any module, please ensure this is as expected: {unmatched_keys}")


@QABCRegistry.register(dispatch_key=LinearProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.linear_quant")
class LinearQuantProcessor(AutoSessionProcessor):
    def __init__(
            self,
            model: nn.Module,
            config: LinearProcessorConfig,
            adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self.include = ConfigSet(config.include)
        self.exclude = ConfigSet(config.exclude)

        self.dist_helper = None
        # 记录被 exclude 层的激活值统计量（debug 模式）
        self._excluded_act_stats = {}

    def is_data_free(self) -> bool:
        """
        判断是否是data free场景
        通过检查 LinearQuantizer 是否data free场景
        
        Returns:
            bool: 是否data free场景
        """
        # Debug 模式下强制返回 False，使生成器携带校准数据以捕获激活值
        from msmodelslim.core.context import get_current_context
        ctx = get_current_context()
        if ctx is not None and ctx.is_enable_debug():
            return False
        return LinearQuantizer(self.config.qconfig).is_data_free()

    def support_distributed(self) -> bool:
        """
        判断是否支持分布式
        通过检查 LinearQuantizer 是否支持分布式来判断
        
        Returns:
            bool: 是否支持分布式
        """
        # 创建一个临时的 LinearQuantizer 实例来检查是否支持分布式
        temp_quantizer = LinearQuantizer(self.config.qconfig)
        return temp_quantizer.support_distributed()

    def post_run(self) -> None:
        _warning_unmatched_pattern("include", self.include)
        _warning_unmatched_pattern("exclude", self.exclude)

    def preprocess(self, request: BatchProcessRequest) -> None:
        # 在preprocess时创建DistHelper，传入prefix信息
        if dist.is_initialized():
            self.dist_helper = DistHelper(request.module, prefix=request.name)
        self._install_quantizer(request.name, request.module)
        # 通过 DTS 调度共享 data-free 权重量化（内层按 weight_quantizer 逐模块过滤）
        if dist.is_initialized() and self.dist_helper is not None:
            self._calibrate_shared_data_free_with_dts(request.name, request.module)

    def postprocess(self, request: BatchProcessRequest) -> None:
        self._save_activation_stats(request.name, request.module)
        self._deploy(request.name, request.module)
        # 清理被 exclude 层的 hook
        for key in list(self._excluded_act_stats.keys()):
            if key.endswith("::_handle"):
                handle = self._excluded_act_stats.pop(key)
                handle.remove()
        self.dist_helper = None

    def _save_activation_stats(self, prefix: str, module: nn.Module) -> None:
        """从 LinearQuantizer 中取出统计量，写入 context 的 flat 格式。"""
        from msmodelslim.core.context import get_current_context
        ctx = get_current_context()
        if ctx is None or not ctx.is_enable_debug():
            return
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, LinearQuantizer):
                continue
            stats = submodule.finalize_debug_stats()
            if stats is not None:
                flat_key = name.replace('.', '_') + '_act'
                ctx["quant_debug"].debug[flat_key] = stats

        # 也写出被 exclude 层的激活值统计量
        for full_name, acc in self._excluded_act_stats.items():
            if full_name.endswith("::_handle"):
                continue
            if acc["_call_count"] == 0:
                continue
            n = acc["_num_elements"]
            m1 = acc["_running_sum"] / n
            m2 = acc["_running_sum_sq"] / n
            var = m2 - m1 * m1
            final = {
                "min": acc["_running_min"],
                "max": acc["_running_max"],
                "mean": round(m1, 6),
                "std": round(var ** 0.5, 6) if var > 0 else 0.0,
                "var": round(var, 6),
                "num_elements": n,
            }
            flat_key = full_name.replace('.', '_') + '_act'
            ctx["quant_debug"].debug[flat_key] = final

    def _install_excluded_act_hook(self, full_name: str, module: nn.Linear) -> None:
        """
        为被 exclude 的层注册 forward pre-hook，在 debug 模式下记录其激活值分布。
        统计量累积到 self._excluded_act_stats 中，在 _save_activation_stats 时写出。
        """
        from msmodelslim.core.context import get_current_context
        ctx = get_current_context()
        if ctx is None or not ctx.is_enable_debug():
            return

        acc = {
            "_call_count": 0,
            "_running_min": None,
            "_running_max": None,
            "_running_sum": 0.0,
            "_running_sum_sq": 0.0,
            "_num_elements": 0,
        }

        def hook(_mod, x):
            x_t = x[0].detach().cpu().to(torch.float32) if isinstance(x, tuple) else x
            x_t = x_t.detach().cpu().to(torch.float32)
            cur_min = x_t.min().item()
            cur_max = x_t.max().item()
            cur_sum = x_t.sum().item()
            cur_sum_sq = (x_t ** 2).sum().item()
            n = x_t.numel()
            if acc["_running_min"] is None:
                acc["_running_min"] = cur_min
                acc["_running_max"] = cur_max
                acc["_running_sum"] = cur_sum
                acc["_running_sum_sq"] = cur_sum_sq
            else:
                acc["_running_min"] = min(acc["_running_min"], cur_min)
                acc["_running_max"] = max(acc["_running_max"], cur_max)
                acc["_running_sum"] += cur_sum
                acc["_running_sum_sq"] += cur_sum_sq
            acc["_num_elements"] += n
            acc["_call_count"] += 1

        handle = module.register_forward_pre_hook(hook)
        self._excluded_act_stats[full_name] = acc
        # 在 postprocess 后清理 hook — 直接存 handle 用于后续 remove
        self._excluded_act_stats[full_name + "::_handle"] = handle

    def _install_quantizer(self, prefix: str, module: nn.Module) -> None:
        for name, submodule in module.named_modules(prefix=prefix):

            if not isinstance(submodule, nn.Linear):
                continue

            if name not in self.include:
                continue

            if name in self.exclude:
                # 即使被 exclude，在 debug 模式下仍记录该层的原始浮点权重分布
                self._record_float_weight_distribution(name, submodule)
                # 同时记录该层的激活值分布（通过 forward pre-hook）
                self._install_excluded_act_hook(name, submodule)
                continue

            self._process_linear(name, submodule)

    def _deploy(self, prefix: str, module: nn.Module) -> None:
        for name, submodule in module.named_modules(prefix=prefix):
            if hasattr(submodule, "deploy"):
                self.model.set_submodule(name, submodule.deploy())

    def _process_linear(self, full_name: str, module: nn.Linear) -> None:
        """
        处理线性层，判断是否需要启用同步操作
        
        同步操作的启用条件：
        1. 分布式已启动 (dist.is_initialized())
        2. 该模块是共享的 (is_shared)
        
        Args:
            full_name: 模块全名
            module: 线性层模块
        """
        quantizer = LinearQuantizer(self.config.qconfig, layer_name=full_name)

        # 判断是否需要启用同步操作
        if self.dist_helper is not None and self.dist_helper.is_shared(full_name):
            quantizer.enable_sync()

        quantizer.setup(module)

        # Debug 模式：记录权重量化前后的数据分布 + 启用激活值 debug 标记
        from msmodelslim.core.context import get_current_context
        ctx = get_current_context()
        if ctx is not None and ctx.is_enable_debug():
            self._record_weight_distribution(full_name, quantizer, module)

            # 启用激活值记录标记（LinearQuantizer.forward() 中会检查）
            quantizer._debug_enabled = True
            quantizer._debug_layer_name = full_name
            debug_layers = ctx["quant_debug"].state.get("debug_layers", [])
            quantizer._debug_record_tensor = _extract_layer_index(full_name) in set(debug_layers)

        self.model.set_submodule(full_name, quantizer)

    def _record_weight_distribution(
        self, full_name: str, quantizer: nn.Module, module: nn.Linear
    ) -> None:
        """记录权重量化前后的数据分布到 context 中。"""
        from msmodelslim.core.context import get_current_context
        from msmodelslim.processor.debug.activation_debug import (
            compute_activation_distribution,
            record_activation_in_context,
        )
        ctx = get_current_context()
        debug_layers = ctx["quant_debug"].state.get("debug_layers", [])
        record_tensor = _extract_layer_index(full_name) in set(debug_layers)

        try:
            # 原始浮点权重
            float_weight = module.weight.detach()

            # 量化后的权重（data-free 可直接调用 forward(None)）
            wq = quantizer.weight_quantizer
            quant_weight = wq.forward(None) if callable(getattr(wq, 'forward', None)) else None

            if quant_weight is not None:
                float_dist = compute_activation_distribution(float_weight)
                quant_dist = compute_activation_distribution(quant_weight)

                debug_ns = ctx["quant_debug"].debug
                if "layer_weights" not in debug_ns:
                    debug_ns["layer_weights"] = []

                entry = {
                    "name": full_name,
                    "float_distribution": float_dist,
                    "quant_distribution": quant_dist,
                }
                if record_tensor:
                    entry["float_weight"] = float_weight.cpu()
                    entry["quant_weight"] = quant_weight.detach().cpu()

                debug_ns["layer_weights"].append(entry)

                # 同时写入扁平格式以兼容旧版 extract_statistics
                flat_key = full_name.replace('.', '_') + '_weight'
                debug_ns[flat_key] = {
                    "min": float_dist["min"],
                    "max": float_dist["max"],
                    "mean": float_dist["mean"],
                    "std": float_dist["std"],
                    "shape": list(float_weight.shape),
                }

                get_logger().info(
                    "Weight %s -- float: min=%.6f max=%.6f mean=%.6f std=%.6f | "
                    "quant: min=%.6f max=%.6f mean=%.6f std=%.6f%s",
                    full_name,
                    float_dist["min"], float_dist["max"], float_dist["mean"], float_dist["std"],
                    quant_dist["min"], quant_dist["max"], quant_dist["mean"], quant_dist["std"],
                    " [tensor saved]" if record_tensor else "",
                )
        except Exception as e:
            get_logger().warning("Failed to record weight distribution for %s: %s", full_name, e)

    def _record_float_weight_distribution(self, full_name: str, module: nn.Linear) -> None:
        """
        仅记录原始浮点权重分布（用于被 exclude 的层）。
        不做量化，不注册 hook。
        """
        from msmodelslim.core.context import get_current_context
        from msmodelslim.processor.debug.activation_debug import compute_activation_distribution

        ctx = get_current_context()
        if ctx is None or not ctx.is_enable_debug():
            return

        try:
            float_weight = module.weight.detach()
            float_dist = compute_activation_distribution(float_weight)

            debug_ns = ctx["quant_debug"].debug
            flat_key = full_name.replace('.', '_') + '_weight'
            debug_ns[flat_key] = {
                "min": float_dist["min"],
                "max": float_dist["max"],
                "mean": float_dist["mean"],
                "std": float_dist["std"],
                "shape": list(float_weight.shape),
            }

            get_logger().info(
                "Weight %s (excluded) -- float: min=%.6f max=%.6f mean=%.6f std=%.6f",
                full_name,
                float_dist["min"], float_dist["max"], float_dist["mean"], float_dist["std"],
            )
        except Exception as e:
            get_logger().warning("Failed to record float weight for %s: %s", full_name, e)

    def _calibrate_shared_data_free_with_dts(self, prefix: str, module: nn.Module) -> None:
        """通过 DTS 调度共享 data-free 权重量化器的 calibrate 计算。"""
        candidates: List[str] = []
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, LinearQuantizer):
                continue
            if name not in self.include or name in self.exclude:
                continue
            wq = submodule.weight_quantizer
            if not wq.is_data_free():
                continue
            if not self.dist_helper.is_shared(name):
                continue
            candidates.append(name)

        candidates.sort()
        if not candidates:
            return

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        get_logger().debug(
            "LinearQuantProcessor DTS: submitting %s shared data-free tasks, rank=%s/%s",
            len(candidates), rank, world_size,
        )

        with DistributedTaskScheduler(self.model) as dts:
            for name in candidates:
                dts.submit(
                    fn=self._dts_calibrate_forward,
                    args=(name,),
                    dependencies=[name + ".weight_quantizer"],
                    parallel=True,
                )
            dts.run()

    def _dts_calibrate_forward(self, module_name: str) -> None:
        """在 executor rank 上执行 weight_quantizer.forward() 完成 calibrate。"""
        lq = self.model.get_submodule(module_name)
        wq = lq.weight_quantizer
        with torch.no_grad():
            _ = wq.forward(None)
