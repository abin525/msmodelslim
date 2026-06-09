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


import gc
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from collections import defaultdict

import torch
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, SerializeAsAny
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QParam, QStorage, QScheme, QABCRegistry
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.linear import LinearQConfig
from msmodelslim.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.core.graph.adapter_filter import filter_adapter_configs_for_processor
from .tlq_utils.train_ops import (
    MinmaxTuneOpConfig,
    RoundTuneOpConfig,
    TLQOp,
    TLQOpConfig,
    create_tlq_op,
    load_tlq_op_class,
)
from .tlq_utils.wrapper import (
    TrainableLinearQuantWrapper,
    linear_qconfig_should_quantize,
)
from .tlq_utils.op_subgraph import partition_op_subgraphs, subgraph_types_for_op_install
from .tlq_utils.trainer import TrainableLinearQuantBlockTrainer

SUPPORTED_LAYER_TYPES = (torch.nn.Linear,)

# 块训练采样时跨 batch 共享的 input_others 字段（见 TrainableLinearQuantBlockTrainer.sampling_inputs）
_SHARED_CACHE_KEYS = ("position_ids", "cache_position", "position_embeddings", "freqs")


def _merge_input_others(request_datas: List[Tuple[List[Any], Dict[str, Any]]]) -> Dict[str, Any]:
    """合并input_others数据
    
    Args:
        request_datas: 请求数据列表，每个元素包含input_ids和input_others
        
    Returns:
        合并后的input_others字典
    """
    merged_input_others = {}

    # 收集所有input_others
    for _, input_others in request_datas:
        for key, value in input_others.items():
            if key not in merged_input_others:
                merged_input_others[key] = []
            merged_input_others[key].append(value)

    # 处理特殊字段
    for key, value in merged_input_others.items():
        if isinstance(value, list) and not all(isinstance(v, torch.Tensor) for v in value):
            if key != "position_embeddings":
                merged_input_others[key] = value[0] if value else None

    return merged_input_others


def _extract_input_ids(request_datas: List[Tuple[List[Any], Dict[str, Any]]]) -> List[Any]:
    """提取所有input_ids

    Args:
        request_datas: 请求数据列表

    Returns:
        所有input_ids的列表
    """
    all_input_ids = []
    for input_ids, _ in request_datas:
        if isinstance(input_ids, list):
            all_input_ids.extend(input_ids)
        else:
            all_input_ids.append(input_ids[0])
    return all_input_ids


def _convert_request_datas_format(request_datas: List[Tuple[List[Any], Dict[str, Any]]]) -> Tuple[
    List[Any], Dict[str, Any]]:
    """将request.datas格式转换为训练器所需的格式
    
    Args:
        request_datas: 请求数据列表
        
    Returns:
        转换后的(input_ids, input_others)元组
        
    Raises:
        ValueError: 当request_datas为空时
    """
    if not request_datas:
        raise ValueError("request_datas不能为空")

    # 提取所有input_ids
    all_input_ids = _extract_input_ids(request_datas)

    # 合并input_others
    merged_input_others = _merge_input_others(request_datas)
    merged_input_others["positional_inputs"] = ()

    return all_input_ids, merged_input_others


def _linear_layer_qconfig_key(block_name: str, submodule_path: str, m: nn.Module) -> str:
    """与 ``build_layer_qconfigs_from_strategies`` 中键一致：整网绝对路径。

    ``block.named_modules()`` 的 ``submodule_path`` 相对当前 ``block``；``pre_run`` 已为每个
    ``Linear`` 设置 ``m.name``（全名）。优先 ``m.name``，否则 ``{block_name}.{submodule_path}``。
    """
    cached = getattr(m, "name", None)
    if isinstance(cached, str) and cached:
        return cached
    if block_name and submodule_path:
        return f"{block_name}.{submodule_path}"
    return block_name or submodule_path


def _get_block_tlq_ops(block: nn.Module) -> List[TLQOp]:
    ops = getattr(block, "_tlq_ops", None)
    if not isinstance(ops, list):
        raise RuntimeError("block has no TLQ ops installed; run preprocess first")
    return ops


def _build_optimizer_param_groups(
    ops: List[TLQOp],
    *,
    global_lr: float,
    lr_multiplier: float,
) -> List[Dict[str, Any]]:
    buckets: Dict[float, List[torch.nn.Parameter]] = defaultdict(list)
    seen: Set[int] = set()
    for op in ops:
        lr = getattr(op.config, "lr", None) or global_lr
        for p in op.train_params.values():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            buckets[float(lr)].append(p)
    if not buckets:
        return [{"params": []}]
    if len(buckets) == 1:
        lr = next(iter(buckets))
        params = buckets[lr]
        if abs(lr - global_lr) < 1e-12:
            groups: List[Dict[str, Any]] = [{"params": params}]
        else:
            groups = [{"params": params, "lr": lr}]
    else:
        groups = [{"params": buckets[lr], "lr": lr} for lr in sorted(buckets)]
    scaled: List[Dict[str, Any]] = []
    for g in groups:
        if "lr" in g:
            scaled.append({**g, "lr": g["lr"] * lr_multiplier})
        else:
            scaled.append(g)
    return scaled


def _prepare_block_tlq_training(
    block: nn.Module,
    *,
    global_lr: float,
    lr_multiplier: float,
) -> Tuple[List[TLQOp], List[Dict[str, Any]]]:
    """取 block 内 TLQ Op 列表并构建 optimizer param groups（训练与快照共用同一 ``ops``）。"""
    tlq_ops = _get_block_tlq_ops(block)
    param_groups = _build_optimizer_param_groups(
        tlq_ops,
        global_lr=global_lr,
        lr_multiplier=lr_multiplier,
    )
    return tlq_ops, param_groups


def _create_fake_quantizer(orig_layer: torch.nn.Linear) -> qir.AutoFakeQuantLinear:
    """创建fake quantizer

    Args:
        orig_layer: 原始层

    Returns:
        fake quantizer实例
    """
    w_q_scheme: QScheme = orig_layer.weight_qconfig.to_scheme()
    group_size = orig_layer.weight_qconfig.ext.get("group_size", -1)
    scale = torch.tensor(orig_layer.scale).reshape(-1)
    offset = torch.tensor(orig_layer.zp).reshape(-1)

    get_logger().debug(
        f"Creating fake quantizer: group_size={group_size}, scale_shape={scale.shape}, offset_shape={offset.shape}")

    w_q_param = QParam(
        scheme=w_q_scheme,
        ext={
            "scale": scale,
            "offset": offset,
            "group_size": group_size,
            "axes": -1,
        }
    )
    x_q_scheme: QScheme = orig_layer.act_qconfig.to_scheme()
    x_q_param = QParam(scheme=x_q_scheme, ext={})
    w_q = QStorage(dtype=w_q_scheme.dtype, value=orig_layer.weight)

    get_logger().debug(f"Fake quantizer parameters: weight_scheme={w_q_scheme}, activation_scheme={x_q_scheme}")

    return qir.AutoFakeQuantLinear.create(
        x_q_param,
        w_q_param,
        w_q,
        orig_layer.bias
    )


class QuantStrategyConfig(BaseModel):
    qconfig: LinearQConfig = Field(description="量化配置")
    include: List[str] = Field(default_factory=lambda: ["*"], description="包含的模块名称")
    exclude: List[str] = Field(default_factory=list, description="排除的模块名称")


class BlockTrainConfig(BaseModel):
    """块级量化校准的训练超参（``TrainableLinearQuantProcessorConfig.train_config``）。

    未指定的 ``lr`` 由 ``TrainableLinearQuantBlockTrainer`` 推导
    （默认 ``lr = 1.0 / iters``，``iters == 0`` 时为 ``5e-3``）。
    各 ``operations[]`` 项可配置独立 ``lr`` 覆盖该全局值。
    优化器实际步长为各组 ``lr * lr_multiplier``。
    """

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
    enable_quanted_input: bool = Field(
        default=False,
        description="前向是否使用已量化激活作为输入（与浮点 teacher 路径相对）",
    )
    train_with_act_quant: bool = Field(
        default=False,
        description=(
            "块级训练前向是否对激活做伪量化（经 x_kernel）；"
            "false 与 autoround 的 train_with_act_quant=False 一致；"
            "导出 IR 仍由 qconfig.act 决定，不受此项影响"
        ),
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

    def to_trainer_init_kwargs(self, *, shared_cache_keys: tuple) -> Dict[str, Any]:
        """组装 ``TrainableLinearQuantBlockTrainer(**kwargs)``（用户字段 + 框架固定默认）。"""
        return {
            "batch_size": 1,
            "iters": self.iters,
            "enable_quanted_input": self.enable_quanted_input,
            "enable_ema_loss": True,
            "lr": self.lr,
            "sampler": "rand",
            "seqlen": 2048,
            "gradient_accumulate_steps": self.gradient_accumulate_steps,
            "batch_dim": 0,
            "amp": False,
            "amp_dtype": torch.float16,
            "not_use_best_mse": self.not_use_best_mse,
            "dynamic_max_gap": -1,
            "infer_bs_coeff": 1,
            "shared_cache_keys": shared_cache_keys,
            "lr_scheduler": None,
        }


def _default_tlq_op_configs() -> List[TLQOpConfig]:
    return [MinmaxTuneOpConfig(), RoundTuneOpConfig()]


class TrainableLinearQuantProcessorConfig(AutoProcessorConfig):
    type: Literal["trainable_linear_quant"] = Field(default="trainable_linear_quant", description="处理器类型标识")
    operations: List[SerializeAsAny[TLQOpConfig]] = Field(
        default_factory=_default_tlq_op_configs,
        min_length=1,
        description="可训练量化管线 OP 配置列表；每项含 type，其余字段由各插件定义",
        validation_alias=AliasChoices("operations", "ops"),
    )
    strategies: List[QuantStrategyConfig] = Field(default_factory=list, description="量化策略配置列表")
    train_config: BlockTrainConfig = Field(
        default_factory=BlockTrainConfig,
        description=(
            "块级可训练量化超参：iters、gradient_accumulate_steps、enable_quanted_input、"
            "train_with_act_quant、lr（或 learning_rate）；各 OP 可单独配置 lr 覆盖全局值；其余由框架默认"
        ),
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
        for item in v:
            if isinstance(item, TLQOpConfig):
                out.append(item)
            else:
                out.append(TLQOpConfig.model_validate(item))
        return out


@QABCRegistry.register(dispatch_key=TrainableLinearQuantProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.processor.trainable_linear_quant")
class TrainableLinearQuantProcessor(AutoSessionProcessor):
    def __init__(
            self,
            model: nn.Module,
            config: TrainableLinearQuantProcessorConfig,
            adapter: Optional[object] = None,
    ) -> None:

        super().__init__(model)
        self.model = model
        self.config = config
        self.adapter = adapter

        self.train_config = config.train_config
        self._train_operation_configs = list(config.operations)

        self.device = torch.device("cpu")
        self.shared_cache_keys = _SHARED_CACHE_KEYS
        self.layer_qconfigs = self.build_layer_qconfigs_from_strategies()

        self.float_output = None
        self.quantized_output = None
        self._global_adapter_configs: List = []

    def support_distributed(self) -> bool:
        return False

    def pre_run(self) -> None:
        # 全局的准备工作
        for n, m in self.model.named_parameters():
            m.requires_grad_(False)
        for n, m in self.model.named_modules():
            if isinstance(m, SUPPORTED_LAYER_TYPES):
                m.name = n
        self._global_adapter_configs = self._load_global_adapter_configs()
        get_logger().debug(
            "Loaded %d global adapter subgraph configs",
            len(self._global_adapter_configs),
        )

    def _load_global_adapter_configs(self) -> List:
        """全模型 adapter 子图配置，``pre_run`` 加载一次，各 block 再按 scope 过滤。"""
        if self.adapter is None or not hasattr(self.adapter, "get_adapter_config_for_subgraph"):
            return []
        raw = self.adapter.get_adapter_config_for_subgraph()
        return raw if isinstance(raw, list) else []

    def _adapter_configs_for_block(
        self,
        op_config: TLQOpConfig,
        block_name: str,
    ) -> List:
        """从 ``pre_run`` 缓存的全量 adapter 中筛出当前 block + Op 启用的子图。"""
        if not hasattr(op_config, "enable_subgraph_type"):
            return []
        return filter_adapter_configs_for_processor(
            self._global_adapter_configs,
            op_config,
            block_name,
        )

    def _run_forward_cpu_outputs(self, request: BatchProcessRequest) -> None:
        """Run forward passes one at a time, storing outputs on CPU to minimize NPU memory."""
        outputs = []
        for data in request.datas:
            args, kwargs = data
            if args or kwargs:
                output = request.module(*args, **kwargs)
                if isinstance(output, (tuple, list)):
                    outputs.append(tuple(o.cpu() if isinstance(o, torch.Tensor) else o for o in output))
                elif isinstance(output, torch.Tensor):
                    outputs.append(output.cpu())
                else:
                    outputs.append(output)
                gc.collect()
                if hasattr(torch, 'npu'):
                    torch.npu.empty_cache()
        request.outputs = outputs

    def preprocess(self, request: BatchProcessRequest) -> None:
        self.device = next(request.module.parameters()).device.type

        self._log_npu_mem("BEFORE_FORWARD")
        self._run_forward_cpu_outputs(request)
        self._log_npu_mem("AFTER_FORWARD")
        self.float_output = [output[0] for output in request.outputs]
        request.outputs = None
        gc.collect()
        if hasattr(torch, 'npu'):
            torch.npu.empty_cache()
        self._log_npu_mem("AFTER_CLEANUP")
        get_logger().info(f"Captured {len(self.float_output)} float outputs")

        with torch.device(device=self.device):
            wrappers_by_path = self._wrap_block_linears(request.name, request.module)
            self._install_tlq_ops(request.name, request.module, wrappers_by_path)
        self._log_npu_mem("AFTER_WRAPPING")

    def _log_npu_mem(self, tag: str) -> None:
        if hasattr(torch, 'npu'):
            allocated = torch.npu.memory_allocated() / 1024**3
            reserved = torch.npu.memory_reserved() / 1024**3
            get_logger().info(f"[MEM {tag}] allocated={allocated:.2f}GB, reserved={reserved:.2f}GB")

    def process(self, request: BatchProcessRequest) -> None:
        self._log_npu_mem("BEFORE_TRAINING")
        get_logger().info(f"Starting quantization training with {self.train_config.iters} iterations")

        trainer = TrainableLinearQuantBlockTrainer(
            **self.train_config.to_trainer_init_kwargs(shared_cache_keys=self.shared_cache_keys),
        )
        tlq_ops, optimizer_param_groups = _prepare_block_tlq_training(
            request.module,
            global_lr=trainer.lr,
            lr_multiplier=trainer.lr_multiplier,
        )

        input_ids, input_others = _convert_request_datas_format(request.datas)
        get_logger().info(f"TLQ training: {len(input_ids)} samples, {len(input_others)} input keys")

        if self.quantized_output is not None:
            input_ids = self.quantized_output
            get_logger().debug("Using quantized output as input for next layer")

        trainer.train_block(
            block=request.module,
            input_ids=input_ids,
            input_others=input_others,
            float_output=self.float_output,
            device=self.device,
            optimizer_param_groups=optimizer_param_groups,
            tlq_ops=tlq_ops,
        )

    def postprocess(self, request: BatchProcessRequest) -> None:
        if self.quantized_output is not None:
            get_logger().debug("Replacing input with quantized output from previous layer")
            for data, out_q in zip(request.datas, self.quantized_output):
                data[0][0][0] = out_q

        if self.train_config.enable_quanted_input:
            get_logger().debug("Running forward pass with quantized input...")
            self._run_forward_if_need(request)
            self.quantized_output = [output[0] for output in request.outputs]
            request.outputs = [(output_f,) + data[1:] for output_f, data in zip(self.float_output, request.outputs)]
            get_logger().debug(f"Generated {len(self.quantized_output)} quantized outputs")

        get_logger().debug("Applying best parameters and unwrapping blocks...")
        with torch.no_grad(), torch.device(device=self.device):
            self._finalize_block_quant(request.name, request.module)

    def post_run(self) -> None:
        for n, m in self.model.named_modules():
            if hasattr(m, "name"):
                delattr(m, "name")

    def _wrap_block_linears(
        self,
        block_name: str,
        block: nn.Module,
    ) -> Dict[str, TrainableLinearQuantWrapper]:
        """将 block 内 Linear 替换为 ``TrainableLinearQuantWrapper``。"""
        wrappers_by_path: Dict[str, TrainableLinearQuantWrapper] = {}
        quantized_count = 0
        skipped_count = 0

        for n, m in block.named_modules():
            if not isinstance(m, SUPPORTED_LAYER_TYPES):
                continue
            layer_key = _linear_layer_qconfig_key(block_name, n, m)
            qc = self.layer_qconfigs.get(layer_key)
            if qc is None:
                continue
            if not linear_qconfig_should_quantize(qc):
                skipped_count += 1
                get_logger().debug(f"Layer '{layer_key}' skipped quantization (qconfig above threshold)")
                continue
            wrapper = TrainableLinearQuantWrapper(
                m,
                linear_qconfig=qc,
                train_with_act_quant=self.train_config.train_with_act_quant,
            )
            wrapper.layer_path = layer_key
            block.set_submodule(n, wrapper)
            wrappers_by_path[layer_key] = wrapper
            quantized_count += 1
            get_logger().debug(f"Layer '{layer_key}' wrapped for quantization")

        get_logger().info(
            f"Block wrapping completed: {quantized_count} quantized, {skipped_count} unquantized"
        )
        return wrappers_by_path

    def _install_tlq_ops(
        self,
        block_name: str,
        block: nn.Module,
        wrappers_by_path: Dict[str, TrainableLinearQuantWrapper],
    ) -> None:
        """按 Op 支持的 subgraph 类型划分 block 子图，创建 TLQ Op 并 bind。"""
        block._tlq_ops = []
        for op_config in self._train_operation_configs:
            op_cls = load_tlq_op_class(op_config)
            adapter_configs = self._adapter_configs_for_block(op_config, block_name)
            op_subgraphs = partition_op_subgraphs(
                subgraph_types_for_op_install(op_cls, op_config),
                model=self.model,
                wrappers_by_path=wrappers_by_path,
                adapter_configs=adapter_configs,
                adapter=self.adapter,
            )
            for subgraph in op_subgraphs:
                try:
                    op = create_tlq_op(op_config, subgraph=subgraph)
                    op.bind()
                    block._tlq_ops.append(op)
                except UnsupportedError:
                    continue

        get_logger().info(
            f"TLQ op binding completed: {len(block._tlq_ops)} op instances"
        )

    def build_layer_qconfigs_from_strategies(self) -> Dict[str, LinearQConfig]:
        """按策略为各 Linear 层分配 ``LinearQConfig``（先匹配策略优先，不在此 dict 的层包装阶段视为无策略）。"""
        qconfigs: Dict[str, LinearQConfig] = {}

        supported_layers = [
            name
            for name, module in self.model.named_modules()
            if isinstance(module, SUPPORTED_LAYER_TYPES)
        ]

        get_logger().info(f"Found {len(supported_layers)} supported layers for quantization")
        get_logger().debug(f"Supported layers: {supported_layers}")

        if not self.config.strategies:
            get_logger().warning("No quantization strategies configured; no layer will receive a trainable qconfig")
            return qconfigs

        get_logger().info(f"Processing {len(self.config.strategies)} quantization strategies")

        for i, strategy_config in enumerate(self.config.strategies):
            get_logger().debug(
                f"Processing strategy {i}: include={strategy_config.include}, exclude={strategy_config.exclude}")
            include_set = ConfigSet(strategy_config.include)
            exclude_set = ConfigSet(strategy_config.exclude)

            strategy_applied_count = 0
            for layer_name in supported_layers:
                if (
                        layer_name in include_set
                        and layer_name not in exclude_set
                        and layer_name not in qconfigs
                ):
                    qconfigs[layer_name] = strategy_config.qconfig
                    strategy_applied_count += 1
                    get_logger().debug(f"Applied strategy {i} to layer '{layer_name}'")

            get_logger().info(f"Strategy {i} applied to {strategy_applied_count} layers")

        get_logger().info(f"Layer qconfigs built: {len(qconfigs)} layers configured")
        return qconfigs

    @torch.no_grad()
    def _finalize_block_quant(
        self,
        block_name: str,
        block: nn.Module,
    ) -> None:
        """最优参数写回 Op → unwrap（保留 listener）→ unbind（解除监听 + subgraph 融合）→ 替换 FakeQuant IR。"""
        ops = _get_block_tlq_ops(block)
        for op in ops:
            op.load_best_params()

        unwrapped: List[tuple[str, str, nn.Module]] = []

        for n, m in block.named_modules():
            if not isinstance(m, TrainableLinearQuantWrapper):
                continue
            layer_key = m.layer_path or _linear_layer_qconfig_key(block_name, n, m)
            get_logger().debug(f"Unwrapping layer '{layer_key}'")
            m.unwrapper()
            unwrapped.append((n, layer_key, m.orig_layer))

        for op in ops:
            op.unbind()

        unwrapped_count = 0
        for n, layer_key, orig_layer in unwrapped:
            with torch.device(device=self.device):
                fake_quantizer = _create_fake_quantizer(orig_layer)
                hook_count = 0
                for hook in orig_layer._forward_pre_hooks.values():
                    if isinstance(hook, qir.HookIR):
                        fake_quantizer = hook.wrapper_module(fake_quantizer)
                        hook_count += 1
                if hook_count > 0:
                    get_logger().debug(f"Applied {hook_count} hooks to layer '{layer_key}'")
                block.set_submodule(n, fake_quantizer)
                unwrapped_count += 1

        if hasattr(block, "_tlq_ops"):
            delattr(block, "_tlq_ops")
        get_logger().info(f"Fused and unwrapped {unwrapped_count} layers")
