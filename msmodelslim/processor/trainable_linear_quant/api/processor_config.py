#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Trainable linear quant processor configuration."""

from __future__ import annotations

from typing import Any, List, Literal

from pydantic import AliasChoices, Field, field_validator, model_validator, SerializeAsAny

from msmodelslim.processor.base import AutoProcessorConfig
from msmodelslim.utils.exception import SchemaValidateError

from msmodelslim.processor.trainable_linear_quant.core.install.ops import (
    MinmaxTuneOpConfig,
    RoundTuneOpConfig,
    TLQOpConfig,
    registered_tlq_op_types,
)
from .strategies import QuantStrategyConfig
from .train_config import BlockTrainConfig
from ..bootstrap.validate import validate_tlq_processor_config


def _default_tlq_op_configs() -> List[TLQOpConfig]:
    return [MinmaxTuneOpConfig(), RoundTuneOpConfig()]


class TrainableLinearQuantProcessorConfig(AutoProcessorConfig):
    type: Literal["trainable_linear_quant"] = Field(
        default="trainable_linear_quant",
        description="处理器类型标识",
    )
    operations: List[SerializeAsAny[TLQOpConfig]] = Field(
        default_factory=_default_tlq_op_configs,
        min_length=1,
        description="可训练量化管线 OP 配置列表；每项含 type，其余字段由各插件定义",
        validation_alias=AliasChoices("operations", "ops"),
    )
    strategies: List[QuantStrategyConfig] = Field(default_factory=list, description="量化策略配置列表")
    train_with_act_quant: bool = Field(
        default=False,
        description=(
            "块级训练前向是否对激活做伪量化（经 x_kernel）；"
            "false 与 autoround 的 train_with_act_quant=False 一致；"
            "导出 IR 仍由 qconfig.act 决定，不受此项影响"
        ),
    )
    enable_quanted_input: bool = Field(
        default=False,
        description="postprocess 是否用已量化激活作为下一 block 输入（层间传播）",
    )
    train_config: BlockTrainConfig = Field(
        default_factory=BlockTrainConfig,
        description=(
            "块级 Trainer 超参：iters、gradient_accumulate_steps、enable_ema_loss、"
            "lr（或 learning_rate）、amp、loss_type；各 OP 可单独配置 lr 覆盖全局值"
        ),
    )
    strict_op_install: bool = Field(
        default=False,
        description="为 true 时任一 TLQ Op 安装失败即抛错；为 false 时跳过并记录 debug 日志",
    )

    @field_validator("operations", mode="before")
    @classmethod
    def _operations_before(cls, v: Any) -> Any:
        if v is None:
            return _default_tlq_op_configs()
        if isinstance(v, dict) and "type" in v:
            v = [v]
        if not isinstance(v, list):
            return _default_tlq_op_configs()
        out: List[TLQOpConfig] = []
        registered = set(registered_tlq_op_types())
        for item in v:
            if isinstance(item, TLQOpConfig):
                out.append(item)
            else:
                if isinstance(item, dict):
                    op_type = item.get("type")
                    if op_type and op_type not in registered:
                        raise SchemaValidateError(
                            f"operations type={op_type!r} is not a registered TLQ op; "
                            f"available types: {sorted(registered)}",
                            action="Please use a supported operation type from the TLQ op registry",
                        )
                out.append(TLQOpConfig.model_validate(item))
        return out

    @model_validator(mode="after")
    def _validate_tlq_config(self) -> "TrainableLinearQuantProcessorConfig":
        validate_tlq_processor_config(self)
        return self


__all__ = ["TrainableLinearQuantProcessorConfig"]
