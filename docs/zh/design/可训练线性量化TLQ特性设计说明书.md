# **msModelSlim 可训练线性量化（TLQ）特性设计说明书**

## 1. 简介

### 1.1 背景

**Trainable Linear Quant**（可训练线性层量化，内部简称 **TLQ**）是 MindStudio-ModelSlim 中面向 `nn.Linear` 的**可训练线性层量化**方案，算法思想对齐 [AutoRound](../quantization_algorithms/quantization_algorithms/autoround.md)：在浮点 teacher 输出约束下，用 SignSGD 优化与量化相关的可学习辅助量，训练结束后写回量化权重并替换为 `AutoFakeQuantLinear` 供 IR 推理。

早期能力由 **`AutoroundQuantProcessor` + `WrapperLinear`**（`processor/quant/autoround*.py`）承载，长期运行中暴露出架构层面的问题，促使本次以 **TLQ** 为名的重构（`processor/quant/trainable_linear_quant/`，配置项 `type: trainable_linear_quant`）。

### 1.2 旧版 AutoRound 的主要弊病

- **单体 Wrapper 过重**：minmax / round / smooth、伪量化公式与参数管理都挤在 `WrapperLinear` 里，靠布尔开关组合，难扩展、难测试。
- **调优能力不可插拔**：新增一种 tuning 往往要改 Wrapper、Processor、trainer等多个组件，无法独立注册配置。
- **子图语义缺失**：Smooth 等能力缺少 `Subgraph` + adapter 表达，norm-linear、OV 等拓扑与 QKV 共用 scale 难以清晰建模。
- **生命周期分散**：参数创建、训练、unwrap、act 融合、快照保存散落在多处，边界不清晰。

在仅 INT、单层 Linear 时尚可维护；一旦涉及多 dtype、多 Op 组合与子图级 Smooth，回归成本明显上升。

### 1.3 重构目标

在保留 AutoRound 训练范式（块级 teacher、SignSGD、可学习 scale/round/smooth）的前提下，TLQ 重点解决：

- **Kernel / Op / Wrapper 三层分离**：Kernel 管伪量化流水线；Op 管可训练参数与 listener，插入具体操作到pipeline；Wrapper 只做前向与参数聚合。
- **Op 插件化**：通过 `operations[]` 配置 minmax / round / smooth 等ops，Processor 只负责安装与调度。
- **可扩展 Kernel**：stage listener + `@register_tlq_kernel`，可拓展至 INT / MXFP 等多种量化格式。
- **算子创建依赖子图**：用 `Subgraph` + adapter 表达安装范围与 Smooth target/source。

入口为 `TrainableLinearQuantProcessor`（`type: trainable_linear_quant`）；旧版 `AutoroundQuantProcessor` 仍保留供迁移对照。

### 1.4 架构总览

TLQ 采用 **Kernel / Op 分离** 架构：

| 层次 | 职责 | 主要代码 |
|------|------|----------|
| Session 调度 | 按 Transformer block 包装、训练、finalize | `processor.py` |
| 子图划分 | wrapped 层 + adapter → `Subgraph` 列表 | `tlq_utils/op_subgraph.py` |
| 层包装 | 持有 w/x 双 Kernel，聚合 Op 可训练参数，执行伪量化前向 | `tlq_utils/wrapper.py` |
| 数学内核 | dtype 分发，六阶段伪量化流水线 + listener | `tlq_utils/kernels/` |
| 训练 Op | 插件化 minmax_tune / round_tune / trainable_smooth | `tlq_utils/train_ops/` |
| 块级训练 | SignSGD + L1 teacher loss | `tlq_utils/trainer.py` |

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

`TrainableLinearQuantProcessor` 注册在 `AutoSessionProcessor` 上。Session 级 `pre_run` / `post_run` 各执行一次；**每个 decoder block** 依次经历 `preprocess → process → postprocess`。下图覆盖从 Session 启动到 IR 落盘的全链路时序。

```mermaid
sequenceDiagram
    autonumber
    participant PROC as Processor
    participant BLK as Block
    participant WR as Wrapper
    participant WK as Kernel
    participant OP as TLQOp
    participant TR as Trainer

    rect rgb(240, 248, 255)
        Note over PROC: pre_run（Session 一次）
        PROC->>PROC: 冻结参数；缓存 adapter 子图配置
    end

    rect rgb(255, 250, 240)
        Note over PROC,OP: preprocess（每个 block）
        PROC->>BLK: 浮点前向，采集 teacher 输出
        PROC->>BLK: 包装 Linear → Wrapper
        PROC->>OP: 划分 Subgraph，安装并 bind Op
        OP->>WK: 注册 listener
    end

    rect rgb(240, 255, 240)
        Note over PROC,TR: process（每个 block）
        PROC->>TR: 启动块级训练
        loop 训练迭代
            TR->>BLK: 量化前向
            BLK->>WR: 伪量化 Linear
            WR->>WK: fake_quantize + listener 调参
            TR->>TR: L1 损失 + SignSGD 更新 Op 参数
        end
        TR->>OP: 最优步保存参数快照
    end

    rect rgb(255, 240, 245)
        Note over PROC: postprocess（每个 block）
        PROC->>OP: 写回最优参数
        PROC->>WR: unwrap 写回量化权重
        PROC->>OP: unbind（解除监听 + 子图融合）
        PROC->>BLK: 替换为 IR 静态量化层
    end

    rect rgb(245, 245, 245)
        Note over PROC: post_run（Session 一次）
        PROC->>PROC: 清理临时状态
    end
```

### 3.1 各阶段说明

| 阶段 | 要点 |
|------|------|
| **pre_run** | Session 级准备：冻结模型参数；缓存 adapter 子图拓扑 |
| **preprocess** | 采集 teacher 输出；包装 Wrapper；安装 TLQOp 并 bind listener |
| **process** | SignSGD 优化 Op 可训练参数；最优步保存参数快照 |
| **postprocess** | 写回最优参数 → unwrap 量化权重 → unbind → 替换 IR 层 |
| **post_run** | 清理 Session 临时状态 |

细节（函数名、Op 划分规则、Finalize 职责边界、策略匹配等）见 §3.2–§3.3 及 §4–§5。

### 3.2 训练时单次 Linear 前向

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

Wrapper 通过 `_collect_train_params(side)` 合并同侧 Op 的 `train_params`，作为 `train_tensors` 传入 Kernel。

### 3.3 策略匹配

`build_layer_qconfigs_from_strategies()` 按 `include/exclude`（`ConfigSet` 通配）分配 `LinearQConfig`；**先匹配策略优先**。

`linear_qconfig_should_quantize(qc)`：weight ≤8bit 或 act ≤8bit 时进入 TLQ 包装（默认阈值 8bit）。

---

## 4. 基类类图与接口设计

TLQ 扩展性的核心在 **Kernel（伪量化数学 + listener 框架）** 与 **Op（可训练参数 + listener 注入）** 两套基类。Wrapper 持有 Kernel 实例；Op 通过 listener 改写 Kernel 流水线中的共享 `ctx`，不参与伪量化公式本身。

### 4.1 Kernel 侧类图

```mermaid
classDiagram
    direction TB

    class FakeQuantStage {
        <<enumeration>>
        QUANT_INPUT
        BEFORE_QPARAM
        QPARAM_READY
        PRE_ROUND
        QUANTIZED
        DEQUANT_OUTPUT
    }

    class FakeQuantPipelineContext {
        +config
        +float_tensor
        +train_tensors
        +normed
        +q_param
        +quantized
        +working_tensor()
        +set_working_tensor()
    }

    class IntFakeQuantContext {
        +min_val
        +max_val
        +min_abs
        +max_abs
    }

    class MxFakeQuantContext {
        +block_max
        +orig_shape
        +pad_len
    }

    class FakeQuantResult {
        +tensor
        +q_param
        +quantized
        +scale()
        +offset()
    }

    class TLQKernel {
        +config
        -driver
        -context_factory
        -listeners
        +add_listener()
        +remove_listeners()
        +fake_quantize()
        -dispatch()
    }

    class FakeQuantListener {
        <<functional>>
        +call()
    }

    class FakeQuantDriver {
        <<functional>>
        +drive()
    }

    FakeQuantPipelineContext <|-- IntFakeQuantContext
    FakeQuantPipelineContext <|-- MxFakeQuantContext
    TLQKernel ..> FakeQuantStage
    TLQKernel ..> FakeQuantListener
    TLQKernel ..> FakeQuantDriver
    TLQKernel ..> FakeQuantPipelineContext
    TLQKernel ..> FakeQuantResult
    FakeQuantListener ..> FakeQuantPipelineContext
```

#### TLQKernel 公开接口

| 方法 | 说明 |
|------|------|
| `add_listener(fn, *, op_id)` | 注册 listener；`op_id` 供 `remove_listeners` 批量移除 |
| `remove_listeners(op_id)` | 移除指定 Op 的全部 listener |
| `fake_quantize(float_tensor, train_tensors=None, return_quantized_weight=False)` | 执行一次伪量化流水线，返回 `FakeQuantResult` |

| `fake_quantize` 参数 | 说明 |
|----------------------|------|
| `float_tensor` | 待伪量化浮点张量（激活或权重） |
| `train_tensors` | 本次调用注入 listener 的可训练张量（来自 Op.train_params） |
| `return_quantized_weight` | `True`：返回 `quantized` 网格（unwrap）；`False`：返回 dequant 浮点（训练 forward） |

#### Listener 契约

- 类型：`FakeQuantListener = Callable[[FakeQuantStage, FakeQuantContext], None]`
- listener **无返回值**；自行判断 `stage` 后**直接改写共享 `ctx`**
- driver 在每个 stage `yield` 后由 `TLQKernel._dispatch` 依次调用全部 listener，再继续后续步骤

#### Driver 扩展

- 类型：`FakeQuantDriver = Callable[[FakeQuantContext], Generator[FakeQuantStage, None, FakeQuantResult]]`
- 通过 `@register_tlq_kernel((QDType, QDType, QScope, bool))` 注册 factory；`create_tlq_kernel(config)` 按 dispatch key 创建实例
- 当前内置：**INT**（`int.py`）、**MXFP**（`mxfp.py`）

#### FakeQuantStage 与典型 Op 挂载点

| Stage | 典型用途 |
|-------|----------|
| `QUANT_INPUT` | Smooth 改写输入（W÷s、X×s） |
| `BEFORE_QPARAM` | Minmax 改写 abs 范围 / block_max |
| `QPARAM_READY` | scale/offset 或 shared_exp 就绪 |
| `PRE_ROUND` | Round 改写 normed / quantized |
| `QUANTIZED` | 量化网格完成 |
| `DEQUANT_OUTPUT` | 组装 `FakeQuantResult` |

---

### 4.2 Op 侧类图

```mermaid
classDiagram
    direction TB

    class TLQOpConfig {
        <<TypedConfig>>
        +type
        +lr
    }

    class TLQOp {
        <<abstract>>
        +op_id
        +config
        +subgraph
        +target_modules
        +subgraph_type
        +bind()
        +unbind()
        +train_params()
        +reset_params()
        +save_best_params()
        +load_best_params()
    }

    class MinmaxTuneOp {
        +bind()
        +unbind()
        +train_params()
    }

    class RoundTuneOp {
        +bind()
        +unbind()
        +train_params()
    }

    class TrainableSmoothOp {
        +bind()
        +unbind()
        +train_params()
    }

    class TrainableLinearQuantWrapper {
        +w_kernel
        +x_kernel
        +register_train_op()
        +forward()
        +unwrapper()
    }

    class TLQKernel {
        +fake_quantize()
        +add_listener()
        +remove_listeners()
    }

    TLQOp <|-- MinmaxTuneOp
    TLQOp <|-- RoundTuneOp
    TLQOp <|-- TrainableSmoothOp
    TLQOp --> TrainableLinearQuantWrapper
    TLQOp ..> TLQKernel
    TrainableLinearQuantWrapper ..> TLQKernel
    TrainableLinearQuantWrapper ..> TLQOp
```

#### TLQOp 抽象接口（子类必须实现）

| 成员 / 方法 | 说明 |
|-------------|------|
| `bind()` | 创建 `nn.Parameter`；向 `TLQKernel` 注册 listener；向 Wrapper `register_train_op` |
| `unbind()` | 训练收尾：通常先 `remove_listeners`，再写入 `subgraph`（见 §3 全局时序图 postprocess） |
| `train_params` | 属性，`{key: nn.Parameter}`；`bind` 之后有效 |

#### TLQOp 基类提供的具体方法

| 方法 | 说明 |
|------|------|
| `reset_params(params)` | 外部快照写回 `train_params` |
| `save_best_params()` | 深拷贝当前参数到 `_best_params`（Trainer 最优步调用） |
| `load_best_params()` | `reset_params(_best_params)`（finalize 前调用） |
| `best_params` | 只读属性，返回 `_best_params` |

#### 工厂

| 函数 | 说明 |
|------|------|
| `create_tlq_op(config, *, subgraph)` | 按 `config.type` 实例化 Op |
| `load_tlq_op_class(config)` | 加载 Op 类（不实例化） |
| Entry point | `msmodelslim.train_operation.plugins` |

#### 内置 Op 与监听 Stage

| Op | subgraph_type | train_params | 监听 Stage |
|----|---------------|--------------|------------|
| MinmaxTuneOp | `linear` | `min_scale`（INT）, `max_scale` | `BEFORE_QPARAM` |
| RoundTuneOp | `linear` | `value` | `PRE_ROUND` |
| TrainableSmoothOp | norm-linear / linear-linear / up-down / ov | `smooth_scale` | `QUANT_INPUT`（w + x） |

---

## 5. 其他接口

### 5.1 Processor 配置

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

### 5.2 TrainableLinearQuantWrapper

| 成员 / 方法 | 说明 |
|-------------|------|
| `w_kernel` / `x_kernel` | 由 `create_tlq_kernel(qconfig)` 创建 |
| `register_train_op(op, side)` | Op 在 `bind` 时注册，用于聚合 `train_params` |
| `forward(x)` | act/weight 伪量化 + `F.linear` |
| `unwrapper()` | weight 最后一次伪量化（`return_quantized_weight=True`），写回 `orig_layer` |

### 5.3 子图工具

| 函数 | 说明 |
|------|------|
| `subgraph_types_for_op_install(op_cls, config)` | 配置驱动的安装子图类型列表 |
| `partition_op_subgraphs(...)` | 按类型划分 block 内 `Subgraph` 列表 |
| `wrappers_from_subgraph(subgraph)` | `layer_path → TrainableLinearQuantWrapper` |
| `iter_subgraph_target_modules(subgraph)` | 遍历子图 target Linear |
| `smooth_source_module(subgraph)` | Smooth act 融合用的 source 模块 |

### 5.4 训练器

- 优化器：SignSGD，只更新 `TLQOp.train_params`
- 损失：masked L1(`output_q`, `float_output`)，backward 前 ×1000
- 最优步：各 Op `save_best_params()`

### 5.5 配置示例

```yaml
- type: "trainable_linear_quant"
    operations:
    - type: minmax_tune
    - type: round_tune
    - type: trainable_smooth
        enable_subgraph_type: [ "ov", "up-down" ]
    train_config:
    iters: 1
    strategies:
    - qconfig: *default_w8a8_dynamic
        include:
        - "*self_attn*"
        - "*.down_proj"

    - qconfig: *default_w4a4_dynamic
        include:
        - "*.up_proj"
        - "*.gate_proj"
```

---

## 6. 设计问答

### 6.1 场景用例是什么？谁会用到？用这个功能来做什么？上一步和下一步是什么？

**回答**：在线性层量化中引入可训练辅助参数（minmax / round / smooth），在浮点 teacher 约束下做低比特（W4A4、W8A8 等）校准量化，用户可以通过在配置文件配置使用。**上一步**：unner 在浮点模型与校准数据就绪后调度本 Processor。**本步**：逐 block 训练并写回量化权重、替换 IR 层。**下一步**：Saver 导出量化模型供 NPU 部署。

### 6.2 用户如何使用？每个参数控制什么？有什么安全风险？

**回答**：通过 YAML 配置 `type: trainable_linear_quant`，配合 `dataset`、`save` 使用。`operations[]` 控制可训练算子及配置；`train_config` 控制块级超参（`iters`、`lr` 等）；`strategies[]` 控制各层 `qconfig` 与 include/exclude。

### 6.3 应用业务流程是怎样的？是否需要修改业务流程？

**回答**：`加载浮点模型与校准数据 → TLQ 逐 Block 训练 → Saver 导出`。不需要修改业务流程。

### 6.4 应用业务流涉及到哪些领域知识和第三方基础设施？要新增和修改哪些领域和基础设施？

**回答**：train smooth 的开启依赖 SmoothQuant 子图。可复用 smooth / anti_outlier 已有子图与 adapter 表达；新增 `linear` 子图、`TLQKernel`、`TLQOp`、`TrainableLinearQuantWrapper`。

### 6.5 若新增和修改领域，新的领域协议是怎样的？后续可能会有什么新的知识组件？

**回答**：Kernel 用 driver 按 stage 驱动、listener 直写 ctx，经 `@register_tlq_kernel` 扩展 dtype；Op 经插件 entry point 注册，生命周期为 `bind → train → load_best_params → unbind`。后续可扩展新 Op、新 Kernel driver、新子图类型及可插拔优化器/损失。

### 6.6 若新增和修改领域组件，服务于什么场景？约束是什么？

**回答**：Kernel 管伪量化公式，Op 管可训练调参，Wrapper 管单层前向，Trainer 管 block 内训练。约束：仅 `nn.Linear`、需校准数据、逐 block 串行、不支持多卡。

### 6.7 领域提出了什么基础设施要求？为什么要与外部交互？

**回答**：需要块级优化器与损失（只更新 Op 参数）、算力显存、校准数据及 model adapter。与 Runner、算法侧（损失/优化定义）、Saver 的交互均为框架内协作，非对外 HTTP。

### 6.8 准备用什么第三方技术完成应用和领域的基础设施诉求？为什么这么选型？怎么确保可靠和安全？

**回答**：优化器采用 SignSGD，与 AutoRound 对齐；损失为块输出 L1，与算法部提供的算法对齐。

### 6.9 整个流程每块的耗时是怎样的？

**回答**：取决于 block 数、`iters`、量化层数、校准样本与硬件。`pre_run`/`post_run` 可忽略；每 block 的 **process**（`iters × gradient_accumulate_steps` 次前反向）包含了训练过程，耗时较长，preprocess、postprocess 次之。

---

## 7. 扩展点

| 扩展 | 方式 |
|------|------|
| 新 Train Op | 继承 `TLQOp` + `TLQOpConfig`，注册到 `msmodelslim.train_operation.plugins`；在 `bind` 创建参数并挂 listener |
| 新 dtype Kernel | 实现 driver + context_factory，`@register_tlq_kernel(...)` |
| Smooth 子图 | model adapter 提供 `get_adapter_config_for_subgraph()`；Op 配置 `enable_subgraph_type` |
| 新子图类型 | 扩展 `Subgraph` dataclass + `iter_subgraph_target_modules` / `smooth_source_module` |

---
