# **msModelSlim 可训练线性量化（TLQ）特性设计说明书**

<table>
    <tr>
        <td>所属SIG组:</td>
        <td>sig-msit</td>
    </tr>
    <tr>
        <td>落入版本:</td>
        <td>待定</td>
    </tr>
    <tr>
        <td>设计人员:</td>
        <td>待定</td>
    </tr>
    <tr>
        <td>日期:</td>
        <td>2026</td>
    </tr>
</table>

**实现代码路径**：[`msmodelslim/processor/quant/trainable_linear_quant/`](../../../msmodelslim/processor/quant/trainable_linear_quant/)

---

## 1. 简介

**Trainable Linear Quant**（可训练线性层量化，内部简称 **TLQ**）是 MindStudio-ModelSlim 中面向 `nn.Linear` 的**块级可训练假量化**方案。在浮点 teacher 输出约束下，用 SignSGD 优化与量化相关的可学习辅助量（min/max scale、round 偏移、smooth scale 等），训练结束后写回量化权重并替换为 `AutoFakeQuantLinear` 供 IR 推理。

TLQ 采用 **Kernel / Op 分离** 架构：

| 层次 | 职责 | 主要代码 |
|------|------|----------|
| Session 调度 | 按 Transformer block 包装、训练、finalize | `processor.py` |
| 子图划分 | wrapped 层 + adapter → `Subgraph` 列表 | `tlq_utils/op_subgraph.py` |
| 层包装 | 持有 w/x 双 Kernel，聚合 Op 可训练参数，执行伪量化前向 | `tlq_utils/wrapper.py` |
| 数学内核 | dtype 分发，六阶段伪量化流水线 + listener | `tlq_utils/kernels/` |
| 训练 Op | 插件化 minmax_tune / round_tune / trainable_smooth | `tlq_utils/train_ops/` |
| 块级训练 | SignSGD + L1 teacher loss | `tlq_utils/trainer.py` |

**入口 Processor**：`TrainableLinearQuantProcessor`（`type: trainable_linear_quant`）。

---

## 2. 代码目录结构

```
msmodelslim/processor/quant/trainable_linear_quant/
├── processor.py              # TrainableLinearQuantProcessor + 配置模型
├── interface.py              # TrainableLinearQuantInterface（adapter 子图适配，可选）
└── tlq_utils/
    ├── wrapper.py            # TrainableLinearQuantWrapper
    ├── trainer.py            # TrainableLinearQuantBlockTrainer
    ├── sign_sgd.py           # SignSGD 优化器
    ├── op_subgraph.py        # 子图划分 + wrappers_from_subgraph
    ├── kernels/
    │   ├── base.py           # TLQKernel + FakeQuantStage
    │   ├── context.py        # FakeQuantPipelineContext / FakeQuantResult
    │   ├── registry.py       # create_tlq_kernel / register_tlq_kernel
    │   ├── int.py            # INT4/INT8 对称仿射 driver
    │   └── mxfp.py           # MXFP4/MXFP8 per-block driver
    └── train_ops/
        ├── base.py           # TLQOp 基类 + 插件工厂
        ├── minmax_tune.py
        ├── round_tune.py
        └── trainable_smooth.py
```

**子图类型**（`core/graph/subgraph_type.py`，与 adapter / anti_outlier 语义对齐）：

| 类型 | adapter 语义 | target 模块 | source 模块（Smooth） |
|------|--------------|-------------|----------------------|
| `linear` | 无 adapter | 单层 Linear | — |
| `norm-linear` | `source=Norm`, `targets=[Linear…]` | `linears[]` | `norm` |
| `linear-linear` | `source=Linear`, `targets=[Linear]` | `linear2` | `linear1` |
| `up-down` | `source=up_proj`, `targets=[down_proj]` | `down_proj` | `up_proj` |
| `ov` | `source=v_proj`, `targets=[o_proj]` | `o_proj` | `v_proj` |

target / source 解析分别由 `iter_subgraph_target_modules`、`smooth_source_module`（`core/graph/subgraph_utils.py`）统一提供。

---

## 3. TLQ 整体调度流程

### 3.1 Session 五阶段总览

`TrainableLinearQuantProcessor` 注册在 `AutoSessionProcessor` 上，对**每个 decoder block** 依次执行 `pre_run → preprocess → process → postprocess → post_run`。

```mermaid
flowchart TB
    subgraph pre [pre_run]
        A1["冻结全模型参数"]
        A2["为 Linear 设置 m.name"]
        A3["缓存 _global_adapter_configs"]
    end

    subgraph preproc [preprocess — 每个 block]
        B1["浮点前向 → float_output（teacher）"]
        B2["_wrap_block_linears<br/>Linear → TrainableLinearQuantWrapper"]
        B3["_install_tlq_ops<br/>partition_op_subgraphs → create_tlq_op → bind"]
    end

    subgraph proc [process — 每个 block]
        C1["构建 SignSGD param_groups"]
        C2["TrainableLinearQuantBlockTrainer.train_block"]
        C3["L1 loss: 量化输出 vs float_output"]
        C4["最优步 save_best_params → Op._best_params"]
    end

    subgraph post [postprocess — 每个 block]
        D1["load_best_params"]
        D2["wrapper.unwrapper()（listener 仍在）"]
        D3["op.unbind()"]
        D4["替换为 AutoFakeQuantLinear"]
        D5["可选 enable_quanted_input 传递下一 block 输入"]
    end

    subgraph endrun [post_run]
        E1["删除临时 m.name"]
    end

    pre --> preproc --> proc --> post --> endrun
```

### 3.2 各阶段关键动作

| 阶段 | 关键动作 |
|------|----------|
| **pre_run** | 全模型 `requires_grad_(False)`；为 `nn.Linear` 设置 `module.name`（整网绝对路径）；若 model adapter 提供 `get_adapter_config_for_subgraph()`，一次性缓存至 `_global_adapter_configs` |
| **preprocess** | 采集当前 block 浮点输出 `float_output`；按 `layer_qconfigs` 将命中策略且 bitwidth 达阈值的 Linear 替换为 `TrainableLinearQuantWrapper`；对每个 `operations[]` 配置划分 `Subgraph`、创建 `TLQOp` 并 `bind()`，写入 `block._tlq_ops` |
| **process** | 从 `block._tlq_ops` 收集 `train_params` 构建 SignSGD 分组；以 `float_output` 为 teacher 做多轮 block 前向 + 反传；最优 loss 步对各 Op 调用 `save_best_params()` |
| **postprocess** | `_finalize_block_quant`（见 §3.3）；可选 `enable_quanted_input` 再跑前向，将量化激活传给下一 block |
| **post_run** | 删除临时 `name` 属性 |

### 3.3 Finalize 顺序（`_finalize_block_quant`）

Finalize 是 TLQ 训练与 IR 推理的衔接点，**顺序固定**：

```mermaid
sequenceDiagram
    participant PROC as Processor
    participant OP as TLQOp
    participant WR as TrainableLinearQuantWrapper
    participant WK as w_kernel
    participant IR as AutoFakeQuantLinear

    PROC->>OP: load_best_params()
    Note over OP: reset_params(_best_params)

    loop 每个 Wrapper
        PROC->>WR: unwrapper()
        WR->>WK: fake_quantize(weight, train_tensors,<br/>return_quantized_weight=True)
        Note over WK: listener 仍生效（如 Smooth W÷s）
        WK-->>WR: FakeQuantResult
        WR->>WR: 写回 orig_layer.weight / scale / zp
    end

    loop 每个 Op
        PROC->>OP: unbind()
        Note over OP: 1. remove_listeners<br/>2. 写入 subgraph（Smooth act 融合）
    end

    loop 每个已 unwrap 的 orig_layer
        PROC->>IR: _create_fake_quantizer(orig_layer)
        PROC->>PROC: 迁移 HookIR，set_submodule
    end

    PROC->>PROC: del block._tlq_ops
```

| 步骤 | 说明 |
|------|------|
| 1. `load_best_params` | 各 Op 将训练期最优快照写回 `train_params` |
| 2. `unwrapper` | **在 listener 仍存在时**对 weight 做最后一次伪量化；`return_quantized_weight=True` 写回量化网格 + scale/offset |
| 3. `unbind` | 解除 listener；需持久化到子图结构的影响在此写入（如 Smooth 对 source 的 act 融合） |
| 4. IR 替换 | 基于 `orig_layer` 上已写回的 weight/scale/zp 创建 `AutoFakeQuantLinear`，迁移 pre_hook |

**职责边界**：依赖 listener 的 weight 提交在 `unwrapper`；`unbind` 只做 listener 清理 + 子图级结构写入（不重复 weight 量化）。

### 3.4 Op 安装与子图划分

```mermaid
flowchart TB
    CFG["operations[] 配置项"]
    CLS["load_tlq_op_class(config)"]
    TYPES["subgraph_types_for_op_install(op_cls, config)"]
    ADPT["filter_adapter_configs_for_processor<br/>（仅含 enable_subgraph_type 的 Op）"]
    PART["partition_op_subgraphs"]
    LIN["_partition_linear_subgraphs<br/>type=linear"]
    ADP["_partition_adapter_subgraphs<br/>norm-linear / ov / …"]
    SG["Subgraph 实例"]
    OP["create_tlq_op(config, subgraph) → bind()"]

    CFG --> CLS --> TYPES --> PART
    CFG --> ADPT --> PART
    PART --> LIN --> SG
    PART --> ADP --> SG
    SG --> OP
```

**划分规则**：

- **`linear`**：block 内每个已 wrapped 的 Linear 单独构成 `LinearSubgraph`（minmax_tune / round_tune）。
- **Smooth 四类**：从 `_global_adapter_configs` 按 block scope + Op 的 `include/exclude` 过滤，经 `build_subgraph_from_adapter_for_tlq` 构建 `Subgraph`；同一 adapter 映射产生**一个** Op 实例（共用一组 `smooth_scale`）。

**子图类型来源（配置驱动）**：

```python
# op_subgraph.subgraph_types_for_op_install
enabled = getattr(config, "enable_subgraph_type", None)
return tuple(enabled) if enabled is not None else op_cls.SUPPORTED_SUBGRAPH_TYPES
```

`TrainableSmoothOpConfig.enable_subgraph_type` 在 pydantic validator 中校验为允许子集；无需额外的 `enabled_subgraph_types` 类方法。

### 3.5 训练时单次 Linear 前向

```
Input x
  → [Smooth] x × smooth_scale          (QUANT_INPUT, x_kernel listener)
  → x_kernel.fake_quantize(x, train_tensors_act)
  → [Smooth] W / smooth_scale          (QUANT_INPUT, w_kernel listener)
  → w_kernel.fake_quantize(weight, train_tensors_weight):
       QUANT_INPUT → abs range
       → [Minmax] patch min_abs/max_abs (BEFORE_QPARAM)
       → compute q_param (scale/offset)
       → affine normalize
       → [Round] patch normed/quantized  (PRE_ROUND)
       → dequantize → tensor
  → F.linear(x, weight_q, bias)
```

Wrapper 通过 `_collect_train_params(side)` 合并同侧已注册 Op 的 `train_params`，作为 `train_tensors` 传入 Kernel。

### 3.6 策略匹配

`build_layer_qconfigs_from_strategies()` 按 `include/exclude`（`ConfigSet` 通配）分配 `LinearQConfig`；**先匹配策略优先**。

`linear_qconfig_should_quantize(qc)`：weight ≤8bit 或 act ≤8bit 时进入 TLQ 包装（默认阈值 8bit）。

---

## 4. 接口设计

### 4.1 Processor 配置

#### TrainableLinearQuantProcessorConfig

| 字段 | 类型 | 说明 |
|------|------|------|
| `type` | `"trainable_linear_quant"` | Processor 标识 |
| `operations` | `List[TLQOpConfig]` | 可训练 Op 列表，默认 `[minmax_tune, round_tune]` |
| `strategies` | `List[QuantStrategyConfig]` | 每层 `LinearQConfig` + include/exclude |
| `train_config` | `BlockTrainConfig` | 块级训练超参 |

#### BlockTrainConfig

| 字段 | 默认 | 说明 |
|------|------|------|
| `iters` | 10 | 训练迭代次数 |
| `gradient_accumulate_steps` | 8 | 梯度累加 |
| `enable_quanted_input` | false | 是否用量化激活作为下一 block 输入 |
| `lr` | `1.0/iters` | 全局基础 lr；各 Op 可单独覆盖 |

---

### 4.2 TrainableLinearQuantWrapper

| 成员 / 方法 | 说明 |
|-------------|------|
| `orig_layer` | 原始 `nn.Linear` |
| `config: LinearQConfig` | weight/act 量化配置 |
| `w_kernel` / `x_kernel` | 由 `create_tlq_kernel(qconfig)` 创建；act 为 FLOAT 或 method=none 时不创建 `x_kernel` |
| `register_train_op(op, side="act"\|"weight"\|"both")` | Op 在 `bind` 时注册到 wrapper，用于聚合 `train_params` |
| `forward(x)` | act/weight 伪量化 + `F.linear` |
| `unwrapper()` | 最后一次 weight 伪量化（`return_quantized_weight=True`），写回 `orig_layer`，返回原始 Linear |

---

### 4.3 TLQKernel

#### 核心 API

```python
class TLQKernel:
    config: QConfig

    def add_listener(self, fn: FakeQuantListener, *, op_id: str) -> None: ...
    def remove_listeners(self, op_id: str) -> None: ...

    def fake_quantize(
        self,
        float_tensor: torch.Tensor,
        train_tensors: Optional[Dict[str, torch.Tensor]] = None,
        return_quantized_weight: bool = False,
    ) -> FakeQuantResult: ...
```

| 参数 | 说明 |
|------|------|
| `float_tensor` | 待伪量化的浮点张量（激活或权重） |
| `train_tensors` | 本次 forward 注入 listener 的可训练张量（来自 Op.train_params） |
| `return_quantized_weight` | `True` 时 driver 返回 `quantized` 网格（unwrap 写回 layer）；`False` 时返回 dequant 浮点结果（训练 forward） |

#### FakeQuantStage

| Stage | 典型用途 |
|-------|----------|
| `QUANT_INPUT` | Smooth 改写输入张量（W÷s、X×s） |
| `BEFORE_QPARAM` | Minmax 改写 abs 范围（INT）或 block_max（MXFP） |
| `QPARAM_READY` | scale/offset（INT）或 shared_exp（MXFP）已就绪 |
| `PRE_ROUND` | Round 改写 normed / 预写 quantized |
| `QUANTIZED` | 整型/格式量化完成 |
| `DEQUANT_OUTPUT` | 组装 `FakeQuantResult` |

#### Listener 契约

- 签名：`Callable[[FakeQuantStage, FakeQuantContext], None]`
- **无 Patch 对象**：listener 自行判断 `stage`，**直接改写共享 `ctx`**（如 `ctx.set_working_tensor`、`ctx.min_abs`、`ctx.quantized`）
- 同一 stage 上 listener 按注册顺序依次执行；driver 在 yield 后继续读取已更新的 ctx

#### FakeQuantPipelineContext / FakeQuantResult

```python
@dataclass
class FakeQuantPipelineContext:
    config: QConfig
    float_tensor: torch.Tensor
    train_tensors: Dict[str, torch.Tensor]
    normed: Optional[torch.Tensor] = None
    q_param: Optional[QParam] = None
    quantized: Optional[torch.Tensor] = None

    def set_working_tensor(self, tensor: torch.Tensor) -> None: ...

@dataclass
class FakeQuantResult:
    tensor: torch.Tensor      # 训练期 dequant 浮点，或 unwrap 期 quantized 网格
    q_param: QParam
    quantized: Optional[torch.Tensor] = None
    # .scale / .offset 来自 q_param.ext
```

INT / MXFP 各自扩展 Context 子类（`IntFakeQuantContext`、`MxFakeQuantContext`），流水线状态为纯 `torch.Tensor`，**不依赖 `QStorage`**。

#### Kernel 注册与创建

- **注册**：`@register_tlq_kernel((QDType, QDType, QScope, bool))`
- **dispatch key**：`(q_dtype, storage_dtype, scope, symmetric)` ← `tlq_kernel_dispatch_key(config)`
- **创建**：`create_tlq_kernel(config)` → 按 `QConfig.dtype` 分发至 INT 或 MXFP factory
- **当前内置**：INT4/INT8（PER_CHANNEL / PER_TOKEN / PER_TENSOR）；MXFP4/MXFP8（PER_BLOCK）

---

### 4.4 TLQOp 插件

#### 工厂与注册

- Entry point：`msmodelslim.train_operation.plugins`
- 创建：`create_tlq_op(config, subgraph=subgraph)`
- 加载类：`load_tlq_op_class(config)`

#### TLQOp 基类契约

| 成员 / 方法 | 说明 |
|-------------|------|
| `subgraph: Subgraph` | 安装作用域子图（含 norm/linear 拓扑） |
| `target_modules: Dict[str, TrainableLinearQuantWrapper]` | 由 `wrappers_from_subgraph(subgraph)` 解析 |
| `subgraph_type: str` | 如 `linear`、`norm-linear`、`ov` |
| `op_id: str` | `{sorted target paths}.{config.type}`，用于 `remove_listeners` |
| `SUPPORTED_SUBGRAPH_TYPES` | 类属性，声明 Op 能力全集 |
| `bind()` | **创建** `nn.Parameter` 并注册 kernel listener + `wrapper.register_train_op` |
| `unbind()` | 训练收尾（见 §3.3）：通常先 `remove_listeners`，再写入 `subgraph` |
| `train_params` | 属性，`{key: nn.Parameter}`，供 Wrapper 与 Trainer 使用 |
| `save_best_params()` | 深拷贝当前参数到 `_best_params` |
| `load_best_params()` | `reset_params(_best_params)` |
| `reset_params(params)` | 通用外部快照写回 |

**参数创建时机**：在 `bind()` 内按 kernel 族 / 子图类型决定创建哪些参数（如 INT 的 minmax 有 `min_scale`，MXFP 无）。

#### 内置 Op 摘要

| Op | type | subgraph_type | train_params | 监听 Stage |
|----|------|---------------|--------------|------------|
| MinmaxTuneOp | `minmax_tune` | `linear` | `min_scale`（INT）, `max_scale` | `BEFORE_QPARAM` |
| RoundTuneOp | `round_tune` | `linear` | `value` | `PRE_ROUND` |
| TrainableSmoothOp | `trainable_smooth` | norm-linear / linear-linear / up-down / ov | `smooth_scale` | `QUANT_INPUT`（w + x） |

**Smooth finalize（`unbind` 第 2 步）**：对 `smooth_source_module(subgraph)` 执行 act×s 等价融合（`apply_smooth_scale_shift`）；target weight 的 ÷s 已在 `unwrapper` 的 listener 路径完成。

#### 配置示例

```yaml
type: trainable_linear_quant
operations:
  - type: minmax_tune
    lr: 0.01
  - type: round_tune
  - type: trainable_smooth
    enable_subgraph_type: [norm-linear, ov]
train_config:
  iters: 10
  gradient_accumulate_steps: 8
  enable_quanted_input: false
  lr: 0.1
strategies:
  - include: ["*"]
    exclude: ["lm_head"]
    qconfig:
      weight: { dtype: int4, scope: per_channel, symmetric: true }
      act:    { dtype: int8, scope: per_tensor, symmetric: true }
```

---

### 4.5 子图工具（op_subgraph / subgraph_utils）

| 函数 | 说明 |
|------|------|
| `subgraph_types_for_op_install(op_cls, config)` | 配置驱动的安装子图类型列表 |
| `partition_op_subgraphs(...)` | 按类型划分 block 内 `Subgraph` 列表 |
| `wrappers_from_subgraph(subgraph)` | `layer_path → TrainableLinearQuantWrapper` |
| `iter_subgraph_target_modules(subgraph)` | 统一遍历子图 **target** Linear（core/graph） |
| `smooth_source_module(subgraph)` | Smooth act 融合用的 **source** 模块 |

---

### 4.6 训练器接口

```python
class TrainableLinearQuantBlockTrainer:
    def train_block(
        self,
        block: nn.Module,
        input_ids,
        input_others,
        float_output,
        device,
        optimizer_param_groups,
        tlq_ops: Sequence[TLQOp],
    ) -> None: ...
```

- 优化器：SignSGD，只更新 `TLQOp.train_params` 中的 `nn.Parameter`
- 损失：masked L1(`output_q`, `float_output`)，backward 前 ×1000
- 最优步：`_save_best_params(tlq_ops)` → 各 Op `save_best_params()`
- param_groups 由 Processor 按 Op 的 `config.lr` 分桶构建

---

## 5. 模块依赖

```mermaid
flowchart TB
    PROC["processor.py"]
    OSG["op_subgraph.py"]
    WRAP["wrapper.py"]
    TR["trainer.py"]
    KERN["kernels/"]
    TOP["train_ops/"]
    SGUTIL["core/graph/subgraph_utils.py"]

    PROC --> TR
    PROC --> WRAP
    PROC --> TOP
    PROC --> OSG
    OSG --> SGUTIL
    OSG --> WRAP
    TOP --> WRAP
    TOP --> KERN
    TOP --> OSG
    WRAP --> KERN
    TOP -.->|"Smooth act 融合"| anti["anti_outlier.subgraph_fusion"]
```

- `wrapper.py` 仅依赖 `kernels/`，不依赖具体 Op
- `train_ops/` 通过 listener 注入 Kernel，无反向依赖
- Op 安装依赖 `core/graph` 的 `Subgraph` dataclass 与 adapter 配置

---

## 6. 扩展点

| 扩展 | 方式 |
|------|------|
| 新 Train Op | 继承 `TLQOp` + `TLQOpConfig`，注册到 `msmodelslim.train_operation.plugins`；在 `bind` 创建参数并挂 listener |
| 新 dtype Kernel | 实现 driver + context_factory，`@register_tlq_kernel(...)` |
| Smooth 子图 | model adapter 提供 `get_adapter_config_for_subgraph()`；Op 配置 `enable_subgraph_type` |
| 新子图类型 | 扩展 `Subgraph` dataclass + `iter_subgraph_target_modules` / `smooth_source_module` |

---

## 7. 当前限制

| 项目 | 状态 |
|------|------|
| 支持层类型 | 当前仅 `nn.Linear` |
| 分布式训练 | `support_distributed()` 返回 `False` |
| per-group（`group_size > 0`） | TLQ Kernel 路径未实现 |
| 非对称 scheme | 需注册对应 dispatch key，否则 `UnsupportedError` |

---

## 8. 一句话总结

**Session** 在 `pre_run` 缓存 adapter，`preprocess` 按 block 将策略命中的 Linear 包成 `TrainableLinearQuantWrapper`，`partition_op_subgraphs` 产出 `Subgraph` 并 **bind TLQOp**；在浮点 teacher 约束下通过 **TLQKernel 六阶段流水线 + listener 直写 ctx** 优化可学习参数；**finalize** 时 `load_best_params → unwrapper（weight 量化写回）→ unbind（解除监听 + subgraph 融合）→ AutoFakeQuantLinear` 供 IR 推理。

---

## 附录：关键类索引

| 类 / 函数 | 文件 |
|-----------|------|
| `TrainableLinearQuantProcessor` | `processor.py` |
| `TrainableLinearQuantProcessorConfig` | `processor.py` |
| `partition_op_subgraphs` / `subgraph_types_for_op_install` | `tlq_utils/op_subgraph.py` |
| `TrainableLinearQuantWrapper` | `tlq_utils/wrapper.py` |
| `TrainableLinearQuantBlockTrainer` | `tlq_utils/trainer.py` |
| `TLQKernel` / `FakeQuantStage` | `tlq_utils/kernels/base.py` |
| `FakeQuantPipelineContext` / `FakeQuantResult` | `tlq_utils/kernels/context.py` |
| `create_tlq_kernel` / `register_tlq_kernel` | `tlq_utils/kernels/registry.py` |
| INT / MXFP driver | `tlq_utils/kernels/int.py`, `mxfp.py` |
| `TLQOp` / `create_tlq_op` | `tlq_utils/train_ops/base.py` |
| `iter_subgraph_target_modules` / `smooth_source_module` | `core/graph/subgraph_utils.py` |
| `Subgraph` 及各子类 | `core/graph/subgraph_type.py` |
