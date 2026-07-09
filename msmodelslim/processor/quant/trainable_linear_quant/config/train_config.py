#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Trainer-only hyperparameters for block-level TLQ optimization."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

import torch
from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class BlockTrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    iters: int = Field(
        default=10,
        ge=0,
        description="块级训练迭代次数；为 0 时 Trainer 使用其内部固定学习率分支",
    )
    gradient_accumulate_steps: int = Field(
        default=8,
        ge=1,
        description="梯度累加步数，用于在有限显存下调节等效 batch",
    )
    lr: Optional[float] = Field(
        default=None,
        gt=0.0,
        validation_alias=AliasChoices("lr", "learning_rate"),
        description="全局基础学习率；未指定时为 1.0 / iters（iters=0 时为 5e-3）",
    )
    not_use_best_mse: bool = Field(
        default=False,
        description=(
            "为 true 时在最后一轮 optimizer.step 之后保存可训练参数（不用 EMA 最优 iter）；"
            "为 false 时按训练 loss 选取最优 iter 快照"
        ),
    )
    enable_ema_loss: bool = Field(
        default=True,
        description=(
            "为 true 时用最近若干 iter mean_loss 滑动平均（avg_loss）与 EMA best 选 checkpoint；"
            "为 false 时用当轮 total_loss 与历史最小值比较（与 autoround 非 EMA 路径一致）"
        ),
    )
    amp: bool = Field(
        default=False,
        description="是否启用自动混合精度（autocast）训练",
    )
    amp_dtype: str = Field(
        default="float16",
        description="AMP 精度类型：float16 或 bfloat16",
    )
    loss_type: Literal["l1", "custom_outlier"] = Field(
        default="l1",
        description=(
            "块级训练损失：l1（与 autoround 一致，L1Loss reduction=none）、"
            "custom_outlier（0.3*全量 L1 + 0.7*3σ 内区域 L1）"
        ),
    )

    def to_trainer_init_kwargs(self) -> Dict[str, Any]:
        """Map user-facing train fields to ``TrainableLinearQuantBlockTrainer`` kwargs."""
        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16}
        return {
            "iters": self.iters,
            "enable_ema_loss": self.enable_ema_loss,
            "lr": self.lr,
            "gradient_accumulate_steps": self.gradient_accumulate_steps,
            "amp": self.amp,
            "amp_dtype": dtype_map.get(self.amp_dtype, torch.float16),
            "not_use_best_mse": self.not_use_best_mse,
            "loss_type": self.loss_type,
        }


__all__ = ["BlockTrainConfig"]
