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

**Trainable Linear Quant**（可训练线性层量化，内部简称 **TLQ**）是 MindStudio-ModelSlim 中面向 `nn.Linear` 的**块级可训练假量化**方案。整体思路对齐 [AutoRound](../quantization_algorithms/quantization_algorithms/autoround.md)：在浮点 teacher 输出约束下，用 SignSGD 优化与量化相关的可学习辅助量（min/max scale、round 偏移、smooth scale 等），训练结束后写回整数量化权重并替换为 `AutoFakeQuantLinear` 供 IR 推理。

与历史 AutoRound 单体实现不同，TLQ 采用 **Kernel / Op 分离** 架构：

| 层次 | 职责 | 主要代码 |
|------|------|----------|
| Session 调度 | 按 Transformer block 包装、训练、unwrap | `processor.py` |
| Op 安装划分 | block 内 wrapped 层 + adapter → `TLQOpInstallSpec` | `tlq_utils/op_install.py` |
| 层包装 | 持有 w/x 双 Kernel，合并 Op 可训练参数，执行伪量化前向 | `tlq_utils/wrapper.py` |
| 数学内核 | `(dtype, scope, symmetric)` 分发，六阶段伪量化流水线 + listener | `tlq_utils/kernels/` |
| 训练 Op | 插件化 minmax_tune / round_tune / trainable_smooth | `tlq_utils/train_ops/` |
| 块级训练 | SignSGD + L1 teacher loss | `tlq_utils/trainer.py` |

**入口 Processor**：`TrainableLinearQuantProcessor`（`type: trainable_linear_quant`）。

---

## 2. 设计目标

1. **Kernel / Op 职责分离**：`TLQKernel` 负责伪量化数学与 stage 流水线；`TLQOp` 负责可训练参数创建与 listener 注入，便于独立扩展。
2. **与 IR 量化体系对齐**：内核 dispatch key 为 `(q_dtype, storage_dtype, scope, symmetric)`，与 `ir/api/impl/int_quantization.py` 一致；unwrap 后落盘 `AutoFakeQuantLinear`。
3. **可扩展 Train Op**：通过配置 `operations[]`（`minmax_tune`、`round_tune`、`trainable_smooth`）向 Kernel 的 `FakeQuantStage` 挂 listener，无需修改 Processor。
4. **块级逐层推进**：以 decoder block 为单位执行 preprocess → train → postprocess，层间可通过 `enable_quanted_input` 传递量化激活。
5. **Smooth 子图**：`TrainableSmoothOp` 与 iter_smooth 共用 adapter 拓扑（`AdapterConfig`）；训练期在 target 上 W÷s + X×s，finalize 时将 activation×s 融合到 source（Norm/Linear）。

---

## 3. 代码目录结构

```
msmodelslim/processor/quant/trainable_linear_quant/
├── __init__.py               # 对外导出
├── interface.py              # TrainableLinearQuantInterface（Smooth 子图适配）
├── processor.py              # TrainableLinearQuantProcessor + 配置模型
└── tlq_utils/
    ├── wrapper.py            # TrainableLinearQuantWrapper
    ├── trainer.py            # TrainableLinearQuantBlockTrainer
    ├── sign_sgd.py           # SignSGD 优化器
    ├── op_install.py         # TLQOpInstallSpec + partition_op_installs
    ├── kernels/
    │   ├── base.py           # TLQKernel + FakeQuantStage
    │   ├── context.py        # FakeQuantPipelineContext / Patch / Result
    │   ├── registry.py       # create_tlq_kernel / register_tlq_kernel
    │   └── int.py            # IntKernel（INT4/INT8 对称仿射）
    └── train_ops/
        ├── base.py           # TLQOp 基类 + 插件工厂
        ├── minmax_tune.py    # MinmaxTuneOp（BEFORE_QPARAM）
        ├── round_tune.py     # RoundTuneOp（PRE_ROUND）
        └── trainable_smooth.py  # TrainableSmoothOp（QUANT_INPUT，子图级）
```

**子图类型**（`TLQOpInstallSpec.subgraph_type`，与 adapter / anti_outlier 语义对齐；TLQ **不**构造 anti_outlier `Subgraph` dataclass）：

| 类型 | adapter 语义 | 用途 |
|------|--------------|------|
| `linear` | 无 adapter | 单层 Linear（minmax_tune / round_tune） |
| `norm-linear` | `source=Norm`, `targets=[Linear…]` | Smooth（如 QKV 共用 scale） |
| `linear-linear` | `source=Linear`, `targets=[Linear]` | Smooth |
| `up-down` | `source=up_proj`, `targets=[down_proj]` | Smooth（MLP） |
| `ov` | `source=v_proj`, `targets=[o_proj]` | Smooth（Attention OV/GQA） |

---

## 4. 整体架构

```mermaid
flowchart TB
    subgraph Config["配置层"]
        PC["TrainableLinearQuantProcessorConfig"]
        QS["QuantStrategyConfig<br/>LinearQConfig + include/exclude"]
        BTC["BlockTrainConfig<br/>iters / lr / grad_accum"]
        OPS["operations[]<br/>minmax_tune / round_tune / trainable_smooth"]
    end

    subgraph Processor["Processor 层"]
        TLP["TrainableLinearQuantProcessor"]
        TLP --> pre_run
        TLP --> preprocess
        TLP --> process
        TLP --> postprocess
        TLP --> post_run
    end

    subgraph Block["Block 内运行时"]
        W["TrainableLinearQuantWrapper × N"]
        OP["TLQOp 实例 × M"]
        TR["TrainableLinearQuantBlockTrainer"]
    end

    subgraph Kernel["伪量化内核"]
        WK["w_kernel: IntKernel"]
        XK["x_kernel: IntKernel?"]
    end

    PC --> TLP
    preprocess --> W
    preprocess --> OP
    W --> WK
    W --> XK
    OP -->|"listen + train_tensors"| WK
    OP -->|"listen + train_tensors"| XK
    process --> TR
    TR -->|"L1 loss vs float_output"| Block
```

---

## 5. Session 级调度（Processor 五阶段）

`TrainableLinearQuantProcessor` 注册在 `AutoSessionProcessor` 上，对**每个 block** 执行下列生命周期。配置来自 `TrainableLinearQuantProcessorConfig`：`operations`、`strategies`、`train_config`。

```mermaid
flowchart TB
    subgraph pre [pre_run]
        PR["冻结全模型参数<br/>给 Linear 设置 m.name<br/>缓存 _global_adapter_configs"]
    end

    subgraph preproc [preprocess]
        P1["浮点前向 → float_output（teacher）"]
        P2["_wrap_block_linears<br/>Linear → TrainableLinearQuantWrapper"]
        P3["_install_tlq_ops<br/>partition_op_installs → create_tlq_op → bind"]
    end

    subgraph proc [process]
        T1["TrainableLinearQuantBlockTrainer.train_block"]
        T2["SignSGD 优化 TLQOp 参数"]
        T3["L1 loss: 量化输出 vs float_output"]
        T4["_snapshot_tlq_params → best_params"]
    end

    subgraph post [postprocess]
        U1["load_block_best_params → unwrapper"]
        U2["post_train_apply（Smooth source act 融合）"]
        U3["unbind listener"]
        U4["替换为 AutoFakeQuantLinear"]
        U5["可选 enable_quanted_input<br/>再跑前向给下一 block"]
    end

    pre --> preproc --> proc --> post --> post_run["post_run: 清理 m.name"]
```

### 5.1 各阶段说明

| 阶段 | 关键动作 |
|------|----------|
| **pre_run** | 全模型 `requires_grad_(False)`；为 `SUPPORTED_LAYER_TYPES`（当前仅 `nn.Linear`）设置 `module.name`；**一次性**调用 `adapter.get_adapter_config_for_subgraph()` 缓存至 `_global_adapter_configs` |
| **preprocess** | 采集当前 block 浮点输出 `float_output`；按 `layer_qconfigs` 将命中策略的 Linear 替换为 `TrainableLinearQuantWrapper`；从缓存 adapter 中按 block scope 过滤，`partition_op_installs` 后安装 `block._tlq_ops` |
| **process** | 构建 SignSGD param_groups；以 `float_output` 为 teacher 做多轮 `block(...)` 前向 + 反传；EMA/best MSE 选取 `best_params` |
| **postprocess** | `_finalize_block_quant`：写回最优 Op 参数 → unwrap 写整型 weight → Smooth source 融合 → unbind → 创建 `AutoFakeQuantLinear`；可选传递 `quantized_output` |
| **post_run** | 删除临时 `name` 属性 |

### 5.2 策略匹配

`build_layer_qconfigs_from_strategies()` 按 `include/exclude`（`ConfigSet` 通配）为层名分配 `LinearQConfig`；**先匹配策略优先**，未命中策略的 Linear 不包装。

`linear_qconfig_should_quantize(qc)` 根据 weight/act bitwidth 判断是否进入 TLQ（阈值默认 8bit：weight ≤8 或 act ≤8）。

---

## 6. 层包装：TrainableLinearQuantWrapper

`TrainableLinearQuantWrapper` 替代被策略命中的 `nn.Linear`，对外保持 `forward(x)` 接口。**Wrapper 不含 Op 逻辑**，只负责伪量化前向与 train_tensors 聚合。

### 6.1 初始化

1. `validate_trainable_linear_qconfig`：校验 weight/act 对应的 Kernel 已在 `register_tlq_kernel` 注册
2. `create_tlq_kernel(weight_qconfig, side="weight")` → `w_kernel`
3. 若激活需要伪量化（非 FLOAT 且 method ≠ none），创建 `x_kernel`
4. 维护 `_act_train_ops` / `_weight_train_ops` 列表，由 Op 通过 `register_train_op` 注册

### 6.2 训练时前向

```mermaid
sequenceDiagram
    participant BLK as Transformer Block
    participant WR as TrainableLinearQuantWrapper
    participant XK as x_kernel
    participant WK as w_kernel
    participant OP as TLQOp listeners

    BLK->>WR: forward(x)
    WR->>WR: 执行 orig_layer pre_hooks
    opt 需要激活量化
        WR->>XK: fake_quantize(x, train_tensors_act)
        OP-->>XK: QUANT_INPUT / BEFORE_QPARAM / ...
    end
    WR->>WK: fake_quantize(weight, train_tensors_weight)
    OP-->>WK: QUANT_INPUT / BEFORE_QPARAM / PRE_ROUND / ...
    WR->>BLK: F.linear(x, weight_q, bias)
```

### 6.3 unwrapper

finalize 前 Processor 已通过 `op.load_block_best_params(best_params)` 将最优参数写回各 Op。随后 `unwrapper()`（无参）执行：

1. 合并 weight 侧 `train_tensors`（含已加载的最优 Op 参数）
2. `w_kernel.fake_quantize(..., return_integer=True)` → 整型权重 + scale/offset
3. 写回 `orig_layer.weight`、`scale`、`zp`、`weight_qconfig`、`act_qconfig`
4. 返回原始 `nn.Linear` 供 Processor 创建 `AutoFakeQuantLinear`

---

## 7. TLQKernel 伪量化流水线

### 7.1 FakeQuantStage（六阶段）

`TLQKernel` 通过 generator driver 驱动伪量化，每步 `yield stage` 后 dispatch 全部 listener：

| Stage | 含义 | IntKernel 动作 |
|-------|------|----------------|
| `QUANT_INPUT` | 量化输入检查点 | （Smooth Op 在此 patch 输入张量） |
| `BEFORE_QPARAM` | 计算 qparam 前 | 计算 abs range（Minmax Op 在此 patch min_abs/max_abs） |
| `QPARAM_READY` | scale/offset 就绪 | 计算 scale/offset |
| `PRE_ROUND` | 舍入前 | 仿射归一化（Round Op 在此 patch quantized） |
| `QUANTIZED` | 整型量化完成 | round + clamp |
| `DEQUANT_OUTPUT` | 反量化输出 | 训练期 dequantize；unwrap 期 `return_integer=True` |

### 7.2 Listener 机制

Op 通过 `kernel.listen(stage, fn, op_id=...)` 注册 listener。listener 返回 `FakeQuantPatch`，可改写：

| Patch 字段 | 改写目标 |
|------------|----------|
| `float_tensor` | 输入浮点张量（Smooth 用于 W/s、X×s） |
| `min_abs` / `max_abs` | abs 范围（Minmax 用于缩放） |
| `normed` | 归一化结果 |
| `quantized` | 预写整型结果（Round 用于 STE round + offset） |

同一 stage 上多个 Op 按注册顺序依次执行；后执行的 Op 能看到前面 patch 后的 ctx。

### 7.3 IntKernel

当前唯一内置 Kernel，注册 INT4/INT8 的 `PER_CHANNEL` / `PER_TOKEN` / `PER_TENSOR` 对称组合。

核心公式（对称仿射）：

```
scale = max(min_abs, max_abs) / max_bound
normed = x / scale
quantized = round(normed).clamp(±max_bound)
output = quantized × scale          # 训练期 dequantize
```

`max_bound` 默认 INT4=7、INT8=127，可通过 `float_storage.ext['max_bound']` 运行期覆盖。

### 7.4 Kernel 注册与创建

- **注册**：`@register_tlq_kernel((QDType, QDType, QScope, bool))`
- **dispatch key**：`(q_dtype, storage_dtype, scope, symmetric)`，由 `tlq_kernel_dispatch_key(config)` 生成
- **创建**：`create_tlq_kernel(config, side="weight"|"act")`

---

## 8. TLQOp 插件体系

### 8.1 设计原则

1. **统一安装上下文**：所有 Op 构造函数接收 `(config, op_install: TLQOpInstallSpec, adapter=...)`；`TLQOp` 基类镜像 `op_install.target_modules`、`op_install.subgraph_type`。
2. **划分上收 Processor**：Op 通过类属性 `SUPPORTED_SUBGRAPH_TYPES` 声明支持全集；安装时 `enabled_subgraph_types(config)` 与 `enable_subgraph_type` 取交集后，由 `op_install.partition_op_installs()` 划分。
3. **划分来源分两类**：
   - **`linear`**：不依赖 adapter，按 block 内已 wrapped 的 Linear 逐层划分。
   - **Smooth 四类**：依赖 `pre_run` 缓存的全量 adapter，再按 block scope + Op include/exclude 过滤后划分。

### 8.2 TLQOpInstallSpec

单条 Op 的安装单元（`tlq_utils/op_install.py`）：

| 字段 | 说明 |
|------|------|
| `subgraph_type: str` | `linear` 或 Smooth 四类之一 |
| `target_modules: Dict[str, TrainableLinearQuantWrapper]` | adapter targets 或单层 path → wrapper |
| `source_module: Optional[nn.Module]` | Smooth 类 source（Norm/Linear）；`linear` Op 为 `None` |

### 8.3 基类契约

通过 entry point `msmodelslim.train_operation.plugins` 注册，工厂 `create_tlq_op(config, op_install=..., adapter=...)` 创建。

| 成员 / 方法 | 作用 |
|-------------|------|
| `op_install: TLQOpInstallSpec` | 安装上下文 |
| `target_modules` / `subgraph_type` | 来自 `op_install` 的快捷字段 |
| `SUPPORTED_SUBGRAPH_TYPES` | 类属性，声明支持的 subgraph 类型全集 |
| `enabled_subgraph_types(config)` | 类方法，支持全集与 `enable_subgraph_type` 的交集 |
| `init_params()` | 创建 `nn.Parameter` |
| `bind()` | 注册 Kernel listener + `wrapper.register_train_op` |
| `unbind()` | `kernel.unlisten(op_id)` |
| `train_params` | 属性，可训练参数 dict，供 Wrapper 传给 Kernel 与快照 |
| `load_block_best_params()` | finalize 前写回 block 级最优 snapshot |
| `post_train_apply(block)` | unwrap 之后调用；Smooth 将 act×s 融合到 source |

### 8.4 子图划分与 Op 安装

```mermaid
flowchart TB
    PROC["_install_tlq_ops"]
    CACHE["_global_adapter_configs<br/>pre_run 缓存"]
    OPCLS["op_cls.enabled_subgraph_types(config)"]
    PART["partition_op_installs"]
    LINEAR["_partition_linear_op_installs<br/>无需 adapter"]
    ADAPTER["_partition_adapter_op_installs<br/>按 block 过滤 adapter"]
    SPEC["TLQOpInstallSpec"]
    CREATE["create_tlq_op(op_install=...) → bind()"]

    PROC --> CACHE
    PROC --> OPCLS --> PART
    PART --> LINEAR
    PART --> ADAPTER
    LINEAR --> SPEC
    ADAPTER --> SPEC
    SPEC --> CREATE
```

Processor `_install_tlq_ops` 对每个 `operations[]` 配置项：

1. `load_tlq_op_class(op_config)` 加载 Op 类
2. 若 Op 含 `enable_subgraph_type`，从 `_global_adapter_configs` 按 block + include/exclude 过滤
3. `partition_op_installs(enabled_subgraph_types, model, wrappers_by_path, adapter_configs)` 产出 `TLQOpInstallSpec` 列表
4. `create_tlq_op(config, op_install=..., adapter=self.adapter)` → `op.bind()` → 追加到 `block._tlq_ops`

### 8.5 内置 Op 与子图对应关系

| Op | type | 支持 subgraph_type | 可训练参数 | 共享 scale 场景 |
|----|------|-------------------|------------|-----------------|
| **MinmaxTuneOp** | `minmax_tune` | `linear` | `min_scale`, `max_scale` | 每层独立 |
| **RoundTuneOp** | `round_tune` | `linear` | `value` | 每层独立 |
| **TrainableSmoothOp** | `trainable_smooth` | `norm-linear` / `linear-linear` / `up-down` / `ov` | `smooth_scale` | **同一 adapter 映射共用一组 scale** |

**QKV 共用 scale 示例**：adapter 配置 `norm-linear`，`source=input_layernorm`，`targets=[q_proj, k_proj, v_proj]`。划分后产生一个 `TLQOpInstallSpec`（`source_module=layernorm`，`target_modules` 含三个 wrapper），对应**一个** `TrainableSmoothOp`、**一组** `_smooth_scale`，三个 Linear 的 w/x kernel 均注册同一 listener。

默认 `operations`：`[MinmaxTuneOpConfig(), RoundTuneOpConfig()]`。

### 8.6 Smooth 子图适配与融合

`TrainableSmoothOp` 依赖 `TrainableLinearQuantInterface.get_adapter_config_for_subgraph()`，与 iter_smooth / flex_smooth 适配器签名一致。

**训练期**（listener，`QUANT_INPUT`）：

- target Linear：`W / s`（weight）、`X × s`（activation）
- source 暂不改动

**finalize**（`post_train_apply`，在 `unwrapper` 之后）：

- target weight 已在 unwrap 路径写回
- 对 **source**（Norm 或 Linear）执行 activation×s 等价融合（`apply_smooth_scale_shift`，对齐 anti_outlier 融合语义）
- OV/GQA：`adapter.get_num_attention_heads()` / `get_num_key_value_heads()`（或 `adapter.config`）用于 scale 按 head 展开

---

## 9. 单次 Linear 前向数据流

```
Input x
  → [Smooth] x × smooth_scale                    (QUANT_INPUT on x_kernel)
  → x_kernel fake_quantize (with act train_tensors)
  → [Smooth] W / smooth_scale                    (QUANT_INPUT on w_kernel)
  → w_kernel fake_quantize:
       QUANT_INPUT
       → compute abs range
       → [Minmax] patch min_abs / max_abs        (BEFORE_QPARAM)
       → compute scale / offset
       → affine normalize
       → [Round] patch quantized                 (PRE_ROUND)
       → dequantize
  → F.linear(x, weight_q, bias)
```

---

## 10. 训练循环与参数优化

```mermaid
flowchart TB
    OPS["block._tlq_ops"]
    OPS --> T1["各 Op.train_params"]
    T1 --> WRAP["Wrapper 合并 train_tensors"]
    WRAP --> FWD["Kernel fake_quantize + listener"]
    FWD --> LOSS["L1(output_q, float_output)"]
    LOSS --> SGD["SignSGD.step<br/>Processor 按 op.config.lr 分组"]
    SGD --> SNAP["_snapshot_tlq_params<br/>EMA / best MSE"]
    SNAP --> FIN["_finalize_block_quant"]
```

`TrainableLinearQuantBlockTrainer` 核心逻辑：

1. 从 `request.datas` 转换 `(input_ids, input_others)`，按 `iters × gradient_accumulate_steps` 随机采样
2. `block(...)` 前向得到 `output_q`
3. 与 preprocess 捕获的 `float_output` 计算 masked L1 损失
4. `scale_loss_and_backward`（loss × 1000）后 `SignSGD.step` + `LinearLR` 衰减
5. 根据 EMA 或最小 loss 调用 `snapshot_state_fn` 保存 `best_params`

优化器只更新 **TLQOp 内的 `nn.Parameter`**，不直接更新 `orig_layer.weight`（unwrap 时一次性写入）。

跨层量化输入：`enable_quanted_input=True` 时，postprocess 将当前 block 量化输出注入下一 block 的 input。

---

## 11. Unwrap 与 IR 衔接

Processor `_finalize_block_quant` 在 postprocess 阶段按**固定顺序**执行：

1. 对所有 Op 调用 `load_block_best_params(best_params)` 写回最优可训练参数
2. 对所有 Wrapper 调用 `unwrapper()` → 整型 weight/scale/zp 写回 `orig_layer`（**保留 listener 至下一步**）
3. 对所有 Op 调用 `post_train_apply(block)`（Smooth：source 上 act×s 融合）
4. 对所有 Op 调用 `unbind()` 移除 listener
5. `_create_fake_quantizer(orig_layer)` 构建 `AutoFakeQuantLinear`（含 scale/offset/group_size）
6. 迁移 `orig_layer` 上的 `HookIR` 到 fake quant 模块
7. `block.set_submodule` 替换 Wrapper，删除 `block._tlq_ops`

至此 block 内 Linear 回到 **IR 可推理** 的静态量化形态，与训练路径解耦。

---

## 12. 配置模型

### 12.1 TrainableLinearQuantProcessorConfig

| 字段 | 类型 | 说明 |
|------|------|------|
| `type` | `"trainable_linear_quant"` | Processor 类型标识 |
| `operations` | `List[TLQOpConfig]` | 可训练 Op 配置，默认 `[minmax_tune, round_tune]` |
| `strategies` | `List[QuantStrategyConfig]` | 量化策略：每层 `LinearQConfig` + include/exclude |
| `train_config` | `BlockTrainConfig` | 块级训练超参 |

### 12.2 BlockTrainConfig

| 字段 | 默认 | 说明 |
|------|------|------|
| `iters` | 10 | 训练迭代次数 |
| `gradient_accumulate_steps` | 8 | 梯度累加步数 |
| `enable_quanted_input` | false | 是否用量化激活作为下一 block 输入 |
| `lr` | `1.0/iters` | 全局基础学习率；各 Op 可单独覆盖 |

### 12.3 配置示例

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

## 13. 模块依赖总览

```mermaid
flowchart TB
    PROC["processor.py"]
    IF["interface.py"]
    OPI["op_install.py"]
    WRAP["wrapper.py"]
    TR["trainer.py"]
    KERN["kernels/"]
    TOP["train_ops/"]

    PROC --> TR
    PROC --> WRAP
    PROC --> TOP
    PROC --> OPI
    PROC -.-> IF
    TOP --> OPI
    WRAP --> KERN
    TOP --> WRAP
    TOP --> KERN
    TOP -.->|"Smooth act 融合"| anti["anti_outlier.subgraph_fusion"]
    TOP -.->|"adapter 子图"| IF
    TR -->|"SignSGD"| TR
```

**依赖关系要点**：

- `wrapper.py` 仅依赖 `kernels/`，不依赖具体 Op 实现
- `op_install.py` 依赖 `wrapper.py` 与 `AdapterConfig`，被 Processor 与 `train_ops/` 共用
- `train_ops/` 依赖 `wrapper.py`、`kernels/`、`op_install.py`，通过 listener 注入，无反向依赖
- Smooth Op 额外依赖 `anti_outlier` 的 `apply_smooth_scale_shift` 与 model adapter（head 数等）

---

## 14. 与 AutoRound / IR 的关系

| 维度 | AutoRound（legacy） | TLQ（本设计） |
|------|---------------------|---------------|
| Processor | `AutoroundQuantProcessor` | `TrainableLinearQuantProcessor` |
| 包装类 | autoround wrapper | `TrainableLinearQuantWrapper` |
| 伪量化实现 | 单体工具函数 | `TLQKernel` 六阶段 driver + `register_tlq_kernel` |
| 调优扩展 | 耦合在 wrapper | `TLQOp` 插件 + stage listener |
| Smooth | 无 / 独立路径 | `TrainableSmoothOp` 集成于 operations |
| IR 对齐 | 部分 | dispatch key 与 `int_quantization` 一致；unwrap → `AutoFakeQuantLinear` |

IR 侧静态 QDQ 仍走 `QFuncRegistry`；TLQ 仅在 **训练期** 使用可微路径 + 可学习参数，最终通过 unwrap 落入 `AutoFakeQuantLinear`。

---

## 15. 当前限制与扩展点

| 项目 | 状态 |
|------|------|
| 支持层类型 | 当前仅 `nn.Linear` |
| per-group（`group_size > 0`） | 未在 TLQ Kernel 路径实现 |
| 非对称 scheme | quantizer config 可配，但 `IntKernel` 未注册对应 key 时会 `UnsupportedError` |
| FP8 / MXFP 内核 | 需新增 `TLQKernel` 子类 + `@register_tlq_kernel` |
| 分布式训练 | `support_distributed()` 返回 `False` |
| 新 Train Op | 继承 `TLQOp` + `TLQOpConfig`，注册到 `msmodelslim.train_operation.plugins` |
| 新 dtype 内核 | 子类 `TLQKernel`，实现 `_fake_quant_driver`，注册 dispatch key |
| Smooth 子图 | 实现 `TrainableLinearQuantInterface`，提供 `AdapterConfig` 列表 |
| QKV fusion 虚拟 V | anti_outlier 支持 QKV fusion OV；TLQ Smooth 当前为标准 OV（单 Linear source） |

---

## 16. 一句话总结

**Session** 在 `pre_run` 缓存 adapter 拓扑，按 block 将策略命中的 Linear 包成 `TrainableLinearQuantWrapper`，`partition_op_installs` 产出 `TLQOpInstallSpec` 并绑定 **TLQOp**；在浮点 teacher 约束下通过 **TLQKernel 六阶段流水线 + listener** 优化 minmax/round/smooth 可学习参数；**finalize** 时写回最优参数 → unwrap 整型权重 → Smooth source act 融合 → unbind → 替换为 `AutoFakeQuantLinear` 供 IR 推理。

---

## 附录：关键类索引

| 类 / 函数 | 文件 |
|-----------|------|
| `TrainableLinearQuantProcessor` | `processor.py` |
| `TrainableLinearQuantProcessorConfig` | `processor.py` |
| `QuantStrategyConfig` / `BlockTrainConfig` | `processor.py` |
| `TrainableLinearQuantInterface` | `interface.py` |
| `TLQOpInstallSpec` / `partition_op_installs` | `tlq_utils/op_install.py` |
| `TrainableLinearQuantWrapper` | `tlq_utils/wrapper.py` |
| `TrainableLinearQuantBlockTrainer` | `tlq_utils/trainer.py` |
| `SignSGD` | `tlq_utils/sign_sgd.py` |
| `TLQKernel` / `FakeQuantStage` | `tlq_utils/kernels/base.py` |
| `FakeQuantPipelineContext` / `FakeQuantPatch` | `tlq_utils/kernels/context.py` |
| `create_tlq_kernel` / `register_tlq_kernel` | `tlq_utils/kernels/registry.py` |
| `IntKernel` | `tlq_utils/kernels/int.py` |
| `TLQOp` / `TLQOpConfig` / `create_tlq_op` | `tlq_utils/train_ops/base.py` |
| `MinmaxTuneOp` / `MinmaxTuneOpConfig` | `tlq_utils/train_ops/minmax_tune.py` |
| `RoundTuneOp` / `RoundTuneOpConfig` | `tlq_utils/train_ops/round_tune.py` |
| `TrainableSmoothOp` / `TrainableSmoothOpConfig` | `tlq_utils/train_ops/trainable_smooth.py` |
