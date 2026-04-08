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

from typing import Any, Callable, Dict, List

import torch
import torch.nn as nn

from msmodelslim.utils.logging import get_logger
from msmodelslim.processor.analysis.layer_operator.metrics.base import LayerOperatorAnalysisMethod


logger = get_logger()


class LinearAverageAnalysisMethod(LayerOperatorAnalysisMethod):
    """
    linear_average 指标实现：
    - 针对每个 DecoderLayer，收集其内部所有 nn.Linear 的浮点与量化输出；
    - 逐 Linear 计算 MSE，再在 DecoderLayer 粒度做均值。
    """

    def __init__(self, adapter: object | None = None):
        # 预留 adapter，当前实现未依赖，可用于后续按模型类型自定义 DecoderLayer 识别逻辑。
        self.adapter = adapter

    @property
    def name(self) -> str:
        return "linear_average"

    def get_hook(self) -> Callable:
        def activation_hook(module, input_tensor, output_tensor, layer_name: str, stats_dict: Dict[str, Any]):
            # output_tensor: Tensor 或 tuple[Tensor,...]，这里只分析主输出 Tensor
            if isinstance(output_tensor, tuple):
                tensor = output_tensor[0]
            else:
                tensor = output_tensor

            tensor = tensor.detach().to("cpu")
            stats_dict[layer_name] = {"output": tensor}

        return activation_hook

    # ------ DecoderLayer / Linear 识别逻辑 ------

    def get_target_decoder_layers(self, model: nn.Module, prefix: str) -> List[str]:
        """
        默认策略：认为 decoder 层名称形如 "<prefix>.layers.<idx>" 或 "model.layers.<idx>"。
        对于不同模型结构，可以后续在适配器中进一步定制或扩展。
        """
        decoder_layers: List[str] = []
        for name, module in model.named_modules(prefix=prefix):
            # 粗粒度约束：名称中包含 ".layers." 且本身有子模块
            if ".layers." in name and any(
                sub_name.startswith(name + ".") for sub_name, _ in model.named_modules(prefix=prefix)
            ):
                decoder_layers.append(name)
        # 去重并保持顺序
        unique_layers: List[str] = []
        for n in decoder_layers:
            if n not in unique_layers:
                unique_layers.append(n)
        return unique_layers

    def get_linear_layers_for_decoder(self, model: nn.Module, decoder_layer_name: str) -> List[str]:
        linear_layers: List[str] = []
        for name, module in model.named_modules(prefix=decoder_layer_name):
            if isinstance(module, nn.Linear):
                linear_layers.append(name)
        return linear_layers

    # ------ 分数计算逻辑 ------

    def compute_decoder_layer_scores(
        self,
        float_stats: Dict[str, Any],
        quant_stats: Dict[str, Any],
        target_decoder_layers: List[str],
    ) -> List[Dict[str, Any]]:
        decoder_scores: List[Dict[str, Any]] = []

        for decoder_name in target_decoder_layers:
            # 找到属于该 DecoderLayer 的所有 linear 层 key
            linear_layer_names = [
                layer_name
                for layer_name in float_stats.keys()
                if layer_name.startswith(decoder_name + ".") or layer_name == decoder_name
            ]

            mse_values: List[torch.Tensor] = []
            for layer_name in linear_layer_names:
                float_entry = float_stats.get(layer_name)
                quant_entry = quant_stats.get(layer_name)
                if not float_entry or not quant_entry:
                    continue

                float_out = float_entry.get("output")
                quant_out = quant_entry.get("output")
                if float_out is None or quant_out is None:
                    continue

                try:
                    mse = torch.nn.functional.mse_loss(float_out.float(), quant_out.float())
                    if torch.isnan(mse).item():
                        logger.warning("Failed to compute MSE for linear layer %s. mse is nan.", decoder_name)
                        continue
                    mse_values.append(mse)
                except Exception as exc:  # pragma: no cover - 防御性分支
                    logger.warning("Failed to compute MSE for linear layer %s. ErrorMsg: %s", layer_name, exc)

            if not mse_values:
                logger.warning("Failed to compute MSE for DecoderLayer %s. mse_values is empty.", decoder_name)
                continue

            score = torch.stack(mse_values).mean().item()
            decoder_scores.append({"name": decoder_name, "score": score})

        return decoder_scores

    # ------ 实现 AnalysisTargetMatcher 抽象接口 ------

    def _matches(self, module: nn.Module) -> bool:
        """
        对于 DecoderLayer 级别分析，这里的匹配用于复用基类的通用层筛选接口。

        由于本方法主要依赖显式的 DecoderLayer / Linear 名称解析，
        这里返回 False，避免在不需要时额外遍历/匹配任意模块。
        未来如需通过通用匹配能力筛选目标层，可在此扩展逻辑。
        """
        return False

