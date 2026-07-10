#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Trainer-only hyperparameters for block-level TLQ optimization."""

from __future__ import annotations

from typing import Literal, Optional

import torch
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

_AMP_DTYPE_MAP = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_ITERS_ZERO_LR = 5e-3
_NEGATIVE_ITERS_DEFAULT = 200


class BlockTrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    iters: int = Field(
        default=10,
        description=(
            "块级训练迭代次数；为 0 时 Trainer 跳过优化；"
            "为负时使用内部默认 200（legacy 行为，经 resolved_iters 解析）"
        ),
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
            "为 false 时用当轮 total_loss 与历史最小值比较"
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
            "块级训练损失：l1（L1Loss reduction=none）、"
            "custom_outlier（0.3*全量 L1 + 0.7*3σ 内区域 L1）"
        ),
    )
    lr_multiplier: float = Field(
        default=5.0,
        gt=0.0,
        description="SignSGD 有效学习率 = resolved_lr × lr_multiplier（高级参数，默认通常无需修改）",
    )
    loss_scale: float = Field(
        default=1000.0,
        gt=0.0,
        description="反向传播前 loss 缩放系数（高级参数）",
    )
    ema_beta: float = Field(
        default=0.7,
        gt=0.0,
        le=1.0,
        description="enable_ema_loss 时 best_loss 的 EMA 衰减系数（高级参数）",
    )
    ema_window_size: int = Field(
        default=5,
        ge=1,
        description="enable_ema_loss 时 mean_loss 滑动平均窗口长度（高级参数）",
    )
    dynamic_max_gap: int = Field(
        default=-1,
        ge=-1,
        description="早停：连续多少 iter 无更优 checkpoint 后停止；-1 表示禁用",
    )

    def resolved_iters(self) -> int:
        """Resolve loop count; negative ``iters`` maps to the legacy default (200)."""
        if self.iters < 0:
            return _NEGATIVE_ITERS_DEFAULT
        return self.iters

    def resolved_lr(self) -> float:
        """解析块级训练基础学习率（未乘 lr_multiplier）。"""
        if self.iters == 0:
            return _ITERS_ZERO_LR
        if self.lr is not None:
            return self.lr
        return 1.0 / self.resolved_iters()

    def resolved_amp_dtype(self) -> torch.dtype:
        return _AMP_DTYPE_MAP.get(self.amp_dtype, torch.float16)

    def effective_optimizer_lr(self) -> float:
        """SignSGD optimizer 使用的学习率（含 lr_multiplier）。"""
        return self.resolved_lr() * self.lr_multiplier


__all__ = ["BlockTrainConfig"]
