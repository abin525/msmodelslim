#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Trainer-only hyperparameters for block-level TLQ optimization."""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

_AMP_DTYPE_MAP = {"float16": torch.float16, "bfloat16": torch.bfloat16}


class BlockTrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    iters: int = Field(
        default=50,
        ge=0,
        description="块级训练迭代次数；为 0 时 Trainer 跳过优化",
    )
    gradient_accumulate_steps: int = Field(
        default=8,
        ge=1,
        description="梯度累加步数，用于在有限显存下调节等效 batch",
    )
    lr: float = Field(
        default=0.05,
        gt=0.0,
        validation_alias=AliasChoices("lr", "learning_rate"),
        description="全局基础学习率",
    )
    save_last_iter: bool = Field(
        default=False,
        description=(
            "为 true 时仅保存 iter 0 与最后一轮 step 前的参数，不按训练 loss 选最优 iter；"
            "为 false 时按 checkpoint 策略选取最优 iter 快照"
        ),
    )
    select_best_by_ema: bool = Field(
        default=True,
        description=(
            "save_last_iter 为 false 时生效："
            "为 true 时用滑动平均 loss 与 EMA 平滑 best 选 checkpoint；"
            "为 false 时用当轮 total loss 与历史最小值比较"
        ),
    )
    amp: bool = Field(
        default=False,
        description="是否启用自动混合精度（autocast）训练",
    )
    amp_dtype: Literal["float16", "bfloat16"] = Field(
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
    loss_scale: float = Field(
        default=1000.0,
        gt=0.0,
        description="反向传播前 loss 缩放系数（高级参数）",
    )
    ema_beta: float = Field(
        default=0.7,
        gt=0.0,
        le=1.0,
        description="select_best_by_ema 时 best_loss 的 EMA 衰减系数（高级参数）",
    )
    ema_window_size: int = Field(
        default=5,
        ge=1,
        description="select_best_by_ema 时 mean_loss 滑动平均窗口长度（高级参数）",
    )
    early_stop_patience: int = Field(
        default=-1,
        ge=-1,
        description="早停：连续多少 iter 无更优 checkpoint 后停止；-1 表示禁用",
    )
    train_seed: int = Field(
        default=42,
        description="块级训练随机种子（用于 sample 打乱与确定性算子）",
    )

    def resolved_amp_dtype(self) -> torch.dtype:
        return _AMP_DTYPE_MAP[self.amp_dtype]


__all__ = ["BlockTrainConfig"]
