# 多卡量化指南

在逐层量化方案中，量化任务通常在单卡上执行。这种方式虽然保证了资源受限场景下的可用性，却限制了量化效率。实际应用中，许多用户拥有多张昇腾 NPU 卡，但现有量化流程并非计算密集型任务，受设备内存容量、Python 单进程机制等因素制约，无法充分利用多卡并行能力。为此，我们引入多卡量化机制，通过多卡、多进程并行执行，充分释放硬件资源，提升量化效率。

本文档面向**后续算法开发者**，说明如何将自定义 **Processor**（算法载体）接入多卡量化框架。开发者需掌握 **DP 多卡量化的工作原理与核心原则**。若接入后仍存在「单进程串行、大循环」等性能瓶颈，可进一步了解 **DTS（DistributedTaskScheduler，任务级并行调度）**，通过任务划分与提交，将执行与同步托管给调度器，在保持语义一致的前提下提升算法执行效率。本文涉及的 DTS 实现与示例代码语法上兼容 **Python 3.8–3.12**（具体环境与依赖组合以仓库发布说明及 CI 为准）。

## DP多卡量化全流水示意图

目前 **msModelSlim** 主要支持基于 DP（数据并行）的多卡量化（集合通信后端常见为 **HCCL** 等）。下图展示了一条典型的 DP 多卡量化流水线，由**离群值抑制（Iterative Smooth，实现与文档中常写作 `IterSmooth`）**和线性层静态量化（LinearQuant）构成：

```text
+--------------------------------------------------------------------------------+
|              DP multi-NPU pipeline (IterSmooth + LinearQuant, sketch)          |
|                                                                                |
|  +-----------------------------+      +-----------------------------+          |
|  | Rank 0                      |      | Rank 1                      |          |
|  | Load (full model replica)   |      | Load (full model replica)   |          |
|  | IterSmooth                  |      | IterSmooth                  |          |
|  |   collect activation (shard)|      |   collect activation (shard)|          |
|           <<-- Sync_Activation_Stats (all_reduce / all_gather) -->>            |
|  |   apply smooth scale        |      |   apply smooth scale        |          |
|  | LinearQuant                 |      | LinearQuant                 |          |
|  |   activation minmax (shard) |      |   activation minmax (shard) |          |
|                   <<-- Sync_MinMax (all_reduce min/max) -->>                   |
|  |   scale/offset; weight DF   |      |   scale/offset; weight DF   |          |
|  +-----------------------------+      +-----------------------------+          |
|                                                                                |
|       Result: identical weights & qparams on every rank after each sync        |
+--------------------------------------------------------------------------------+
```

### Load（加载）

| 步骤 | 说明 |
| --- | --- |
| `Load (full model replica)` | 每个 rank **加载完整模型副本**（权重拓扑与参数量与单卡一致）；DP 下各 rank 初始权重完全相同。 |

### IterSmooth（离群值抑制 / Iterative Smooth）

| 步骤 | 说明 |
| --- | --- |
| `IterSmooth` | 离群值抑制（Iterative Smooth）阶段；本段内顺序为**本 rank**采集激活统计 → 跨 rank 聚合 → 应用 smooth scale。 |
| `collect activation (shard)` | 各 rank 在本地校准分片（calib shard）上前向，**收集激活**统计（聚合前仅本 rank 可见的统计）。 |
| `<<-- Sync_Activation_Stats (all_reduce / all_gather) -->>` | **本 rank**统计完成后、写入 smooth 之前，跨 rank 聚合激活侧统计。IterSmooth 路径上常见为由 Observer 对齐的 min/max 等；其他静态量化路径若需要列表、直方图等更细粒度统计，通常使用 `all_gather`（或等价合并策略）再汇总，使各 rank 基于**同一套全局统计**计算 smooth。 |
| `apply smooth scale` | 在聚合后的统计上计算并应用 smooth scale，写回模型权重及相关 buffer。 |

### LinearQuant（nn.Linear 量化）

| 步骤 | 说明 |
| --- | --- |
| `LinearQuant` | 线性层静态量化；本段内顺序为**本 rank**激活 minmax → 跨 rank 聚合 → 写回激活量化参数并完成权重量化。 |
| `activation minmax (shard)` | 在本 rank 的校准分片上对**激活**进行 min/max（或其他静态量化所需统计）观测。 |
| `<<-- Sync_MinMax (all_reduce min/max) -->>` | 对 min/max 等统计进行跨 rank 聚合，使激活量化参数（scale/offset/clip 等）在各 rank 上保持一致。 |
| `scale/offset; weight DF` | 根据聚合后的统计写回**激活**量化参数（scale/offset 等）；权重侧为 Data-Free 等**确定性**权重量化，`weight DF` 表示该路径。 |

>[!note]  说明  
>动态量化路径通常不依赖校准统计跨 rank 同步，因此本文示例聚焦「需要同步统计量」的静态量化主路径；动态量化本身并非不支持。

从流程可见，初始模型加载（Load）后，每个 rank 都拥有完整且相同的模型副本。经过 IterSmooth 和 LinearQuant 两个阶段的处理后，各 rank 仍保持一致：

* **相同的量化权重**：IterSmooth 阶段，每个 rank 计算出相同的 Smooth 参数并应用；LinearQuant 阶段的 Data-Free 权重量化算法具有确定性，因此最终量化权重在各 rank 上一致。
* **相同的激活量化参数**：LinearQuant 阶段，基于 Min/Max 计算激活量化参数时，通过 `reduce_min`/`reduce_max` 等操作在多 rank 间同步 Min/Max 统计值，所有 rank 使用相同的 Min/Max 计算量化参数，结果保持一致。

**核心原则**：DP 多卡量化的核心原则是**所有 rank 必须保持参数一致（包括模型权重和量化参数）**。

## Processor支持DP多卡量化

在 **msModelSlim** v1 架构中，**算法的载体是 Processor**。算法多基于 PyTorch 编写，通常采用单进程思维，较少考虑多进程场景。要接入多卡，需明确「**本 rank 统计** → 必要时的跨 rank 聚合 → 基于全局一致统计更新状态」这条链路，并在实现中显式体现。

### 基本原则

1. **核心原则（与上文流水线一致）**：在 DP 下，每个 rank 持有**完整模型副本**。任一 Processor 执行结束后，各 rank 上的**模型权重与量化相关状态**（observer 累积量、scale、hook 状态等）必须**一致**，否则在**后续层前向计算**以及**导出阶段**可能出现 rank 间不可预期的数值或行为分歧。
2. **本地分片 + 全局聚合**：校准数据通常按 rank 分片（calib shard）。若某阶段只产生**本 rank 统计**（来自本地 calib shard），在将其作为全局一致状态写回前，必须在算法内通过 `all_reduce` / `all_gather` + 合并，或经由 **Observer / Quantizer 的 `sync` 路径**（见下节案例），得到**各 rank 相同的聚合结果**后再写回。
3. **共享模块**：若同一参数在多个「逻辑位置」复用（`DistHelper.is_shared(name)` 为真），统计或权重量化更新必须在各 rank 间对齐，避免某一 rank 更新了共享权重而其他 rank 未同步。
4. **职责边界**：**Processor 内的算法实现按「标准 DP」建模**（全副本、分片校准、同步后一致）。**专家并行（EP）** 等与「按 rank 切分不同专家权重」相关的裁剪、调度与全局开关，由 **model adapter** 与框架侧机制处理，详见本文「DP vs EP」一节。**不要在 Processor 内自行假设 EP 拓扑**。

### 编写案例

下面用仓库内已有实现说明两类典型接入方式：**离群值抑制（Iterative Smooth，统计 + hook）** 与**激活 per-tensor MinMax（observer + sync）**。

#### IterSmoothProcessor

`IterSmoothProcessor` 在采集激活统计时，通过 `DistHelper` 判断模块是否共享，并驱动 `MsMinMaxObserver.update(..., sync=...)`，在多 rank 间对齐 min/max 等统计，再计算 smooth 相关量。

在 `preprocess` 中，分布式初始化后构造 `DistHelper` 并注入 `IterStatsCollector`：

```python
    def preprocess(self, request: BatchProcessRequest) -> None:
        # 在preprocess时创建DistHelper，传入prefix信息
        if dist.is_initialized():
            self.dist_helper = DistHelper(request.module, prefix=request.name)
            self.stats_collector.set_dist_helper(self.dist_helper)
```

采集 hook 内根据 `is_shared` 决定是否对 observer 启用同步：

```python
            # 根据模块是否共享决定是否同步
            sync = self.dist_helper.is_shared(name) if self.dist_helper is not None else False
            self.minmax_observers[name].update(tensor, sync=sync)
            coming_min, coming_max = self.minmax_observers[name].get_min_max()
            ...
                self.channel_max_observers[name].update(shifted_tensor, sync=sync)
            else:
                ...
                self.channel_max_observers[name].update(abs_tensor, sync=sync)
```

该类显式声明支持多卡：

```python
    def support_distributed(self) -> bool:
        return True
```

IterSmooth 的路径是「hook 采集 → Observer 带 sync 聚合 → 再 `iter_smooth` 应用 scale」。自定义的同类 Processor 应保证：凡影响最终写入模型的量，都先在各 rank 间对齐统计或对齐写回。

#### ActPerTensorMinmax

静态激活 per-tensor MinMax 由 `ActPerTensorMinmax` 实现：`forward` 将张量送入 `MsMinMaxObserver`，第二个参数为 `self.sync`（由外层 `LinearQuantizer.enable_sync()` 等在分布式共享层上开启）。

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.minmax_observer.update(x, self.sync)
        min_val, max_val = self.minmax_observer.get_min_max()
        self.q_param = calculate_qparam(
            min_val=min_val,
            max_val=max_val,
            q_dtype=QDType(self.config.dtype),
            q_scope=QScope(self.config.scope),
            symmetric=self.config.symmetric,
        )
        return fake_quantize(QStorage(dtype=QDType.FLOAT, value=x), self.q_param).value
```

`AutoActQuantizer` 默认 `sync = False`，需由上层在确认「该层在多卡间需要同一套 min/max」时调用 `enable_sync()`：

```python
    def enable_sync(self):
        """
        启用同步操作
        子类可以重写此方法以实现更复杂的同步逻辑
        """
        self.sync = True
```

激活 MinMax 类算法在 DP 下的关键是：`update(..., sync=True)` 时 Observer 内部完成跨 rank 聚合，得到的 `min_val`/`max_val` 在各 rank 一致，再计算 `q_param`。

### support_distributed

实现并验证 DP 行为后，应重写 `support_distributed()` 并返回 `True`，否则 `DPLayerWiseRunner` 会在启动前收集「不支持分布式的 Processor」并拦截多卡运行。

```python
        unsupported_processors = [processor for processor in processors if not processor.support_distributed()]
        
        return unsupported_processors
```

**务必在真实多卡环境跑通后再开启该标志**：若实现并未保证各 rank 状态一致，仅将 `support_distributed` 改为 `True` 会导致**静默分歧**（不同 rank 导出或数值不一致）。

## Processor接入任务级并行调度（DTS）

多卡 DP 解决的是「校准分片 + 统计同步」问题。若算法内部仍有**大量彼此可并行的子任务**（例如多路共享层上重复的 data-free 权重量化），在单进程里顺序执行会成为瓶颈。此时可使用 **DistributedTaskScheduler（DTS）**：将任务拆分成「可调用对象 + 参数 + 依赖」，由调度器在**各 rank 上执行**，在波次内并行、波次间按依赖串行，并在同步阶段将 owner rank 上的结果对齐到全体。

### DTS 解决什么问题

多卡 **DP** 已解决「校准数据分片、统计跨 rank 聚合」问题。但若**算法阶段**在每个 rank 上仍完整重复执行同一条子任务链（例如同一层内多步 `T1→T2→T3→T4`），则**算力重复**，实际耗时约等于「单 rank 串行跑完全链」，多卡难以缩短该段耗时。**一致性**要求各 rank 最终模型状态一致，并**不要求**每个 rank 必须执行完全相同的子任务序列——可以将可并行的子任务拆分到不同 rank，再在短 **同步段** 内对齐。

下面两幅图对比**同一套四步子任务**在「仅传统 DP 式重复」与「`DPLayerWiseRunner` + DTS」下的差异（示意 `world_size = 2`；子任务 `T1…T4` 为占位符，可对应 QuaRot 旋转、shared 层 data-free 权重量化等）。

**模式一：当前常见 DP 行为——各 rank 内算法子任务完整串行、彼此重复**

前向/校准可按层分 shard，但算法子任务仍常在每 rank 内以 `T1→T2→T3→T4` 整链串行执行，两卡各跑一遍。

```text
+--------------------------------------------------------------------------------+
| DPLayerWiseRunner (world_size = 2)                                             |
|                                                                                |
|  +-----------------------------+      +-----------------------------+          |
|  | Rank 0                      |      | Rank 1                      |          |
|  | Layer shard / forward       |      | Layer shard / forward       |          |
|  | Algorithm (serial chain):   |      | Algorithm (serial chain):   |          |
|  |   T1 -> T2 -> T3 -> T4      |      |   T1 -> T2 -> T3 -> T4      |          |
|  | Cost ~ T1+T2+T3+T4          |      | Cost ~ T1+T2+T3+T4          |          |
|  +-----------------------------+      +-----------------------------+          |
|                                                                                |
|  Wall-clock ~ (T1+T2+T3+T4) per rank; 2 NPUs do not halve this unless split    |
+--------------------------------------------------------------------------------+
```

**模式二：引入 DTS——子任务跨 rank 并行执行，再以同步段对齐 DP 一致性**

同一层内可示意如下：`T1` 与 `T2` 并行，再 `T3` 与 `T4` 并行；每个计算段后分别接同步开销 `S1/S2/S3/S4`（示意，不要求严格一一对应具体算子）。

```text
+--------------------------------------------------------------------------------+
| DPLayerWiseRunner + DistributedTaskScheduler (DTS)                             |
|                                                                                |
|  +-----------------------------+      +-----------------------------+          |
|  | Rank 0                      |      | Rank 1                      |          |
|  | Layer shard / forward       |      | Layer shard / forward       |          |
|  | Subtasks: T1 , T3           |      | Subtasks: T2 , T4           |          |
|  +-----------------------------+      +-----------------------------+          |
|                                                                                |
|  +--------------------------------------------------------------------------+  |
|  | Sync (broadcast / all_gather / ...) -> aligned model state on all ranks  |  |
|  +--------------------------------------------------------------------------+  |
|                                                                                |
|  +-----------------------------+      +-----------------------------+          |
|  | Rank 0: globally consistent |      | Rank 1: globally consistent |          |
|  +-----------------------------+      +-----------------------------+          |
|                                                                                |
|  Wall-clock ~ max(T1,T2)+S1 + max(T3,T4)+S2 + S3 + S4                           |
+--------------------------------------------------------------------------------+
```

直观加速比可写为：

- 串行基线：`T_serial = T1 + T2 + T3 + T4`
- DTS 近似：`T_dts = max(T1,T2) + max(T3,T4) + (S1 + S2 + S3 + S4)`
- 加速比：`Speedup = T_serial / T_dts`

当任务较均衡（例如 `T1≈T2≈T3≈T4≈T`）且 `Si << Ti` 时：

- `T_serial ≈ 4T`
- `T_dts ≈ 2T + ΣSi ≈ 2T`
- 因此 `Speedup ≈ 4T / (2T) = 2`，即接近线性加速（以 2 张卡为例）。

**实现机制**：DTS 采用接近进程池的提交方式：`submit(fn, args=(), kwargs=None, dependencies=..., sync_fn=..., parallel=True)`。调度器只负责调度与同步，执行时会直接调用 `fn(*args, **kwargs)`。

`submit` 签名建议按以下语义理解（与代码实现一致）：

- `fn: Callable[..., Any]`：任务执行体；不注入额外 exec context。
- `args: Tuple[Any, ...] = ()`：显式位置参数，最终透传到 `fn(*args, **kwargs)`。
- `kwargs: Optional[Dict[str, Any]] = None`：显式关键字参数，`None` 等价于 `{}`。
- `dependencies: Optional[List[str]] = None`：模块路径列表；用于 wave 冲突检测与默认同步模块定位；提交时即校验 `get_submodule` 合法性。
- `sync_fn: Optional[Callable[[TaskExecutionRecord, TaskSyncContext], Any]] = None`：任务级同步函数；优先级高于模块级 `DTSMixin.distributed_sync`。
- `parallel: bool = True`：任务级并行意图；其生效值会在 `submit` 处规范化：
  - `effective_local_only = scheduler.disable_parallel or scheduler.get_global_disable_parallel() or (not parallel)`
  - `inner_parallel = not effective_local_only`
  - `inner_parallel` 不同会触发新 wave（即使 `dependencies` 无冲突）。

示例：

```python
# 跨 rank 并行任务
scheduler.submit(run_quant, args=(layer_name,), dependencies=[layer_dep], parallel=True)

# 本地全 rank 任务（常用于不需要跨 rank owner/同步的阶段）
scheduler.submit(run_local_stage, args=(layer_name,), dependencies=[layer_dep], parallel=False)
```

调度器按 **波次（wave）** 切分：依赖无冲突且 **`parallel` 规范化后一致**的任务可在同一波次内由不同 rank 并行执行；每波结束后进入同步，将 owner rank 上的状态对齐到全体。因此 `dependencies`（模块路径列表）既用于**波次冲突检测**，也用于同步阶段按路径解析 `nn.Module`（或在提供 `sync_fn` 时走自定义同步）。波次按提交顺序依次执行，波次内由调度器分配 shared 任务的 executor（owner），并在同步阶段对齐模块状态。

**重要约束**：

* `dependencies` 中每条路径必须是当前根模型上合法的 `nn.Module.get_submodule` 路径；DTS 在 `submit(...)` 时即做校验，非法路径会直接抛错。
* **波次冲突检测**会考虑**路径前缀关系**：例如已存在依赖 `a.b` 时，新任务依赖 `a.b.c`（或反向）也会判定冲突并进入下一 wave，避免同步阶段对父子模块产生竞态。

### 任务定义：`(fn, args, kwargs, dependencies, sync_fn, parallel)`

任务以「可调用对象 + 参数」表达，并通过关键字参数提供调度/同步所需的元信息（详见 `msmodelslim/utils/distributed/task_scheduler/`）。

| 概念 | 形式 | 含义 |
| --- | --- | --- |
| `fn` | `Callable` | 待执行的业务函数/闭包。DTS 执行时直接调用 `fn(*args, **kwargs)`；若需要 `model/rank/world_size` 等上下文，建议通过闭包或 `functools.partial` 捕获。 |
| `args` | `Tuple[Any, ...]` | 显式位置参数，传给 `fn(*args, **kwargs)`。 |
| `kwargs` | `Optional[Dict[str, Any]]` | 显式关键字参数，`None` 视作空字典。 |
| `dependencies` | `List[str]` | **依赖的模型节点路径列表**：既用于**波次冲突检测**，也用于同步阶段按路径解析 `nn.Module`；每条必须是合法 `get_submodule` 路径，且在 `submit` 时校验。 |
| `sync_fn` | `Optional[Callable]` | 可选同步函数，签名 `sync_fn(record, sync_ctx)`；用于覆盖默认模块同步策略。 |
| `parallel` | `bool`，默认 `True` | 任务级并行意图：与 `DistributedTaskScheduler.disable_parallel`、全局 `set_global_disable_parallel` 组合后决定是否使用跨 rank owner/队列语义；与当前 wave 的 `parallel` 提交语义不一致时会**单独成波**。 |
| `task_id` | 内部生成 | DTS 内部生成的调试标识（例如 `w0_t0`），便于日志定位。 |

### 自定义模块同步：`DTSMixin`

当某些模块的“状态一致”并不能用默认的参数/缓冲区广播覆盖时，可让该模块混入 `DTSMixin` 并实现成员函数 `distributed_sync(record, sync_ctx)`（**无 task 参数**；与任务级 `sync_fn` 签名一致）。

同步阶段优先级为：

- `sync_fn`（任务级覆盖）
- `DTSMixin.distributed_sync()`（模块级自定义；**必须**混入 `DTSMixin`，否则不会走该分支）
- 默认同步函数（参数/缓冲区同步）

`dependencies` 指向**父模块**时，默认同步会遍历该子树内的各个 `nn.Module` 节点：对每个节点仅同步其**直系** `Parameter` / `buffer`（与 `default_module_state_sync` 的 `recurse=False` 语义一致）；若某子节点混入了 `DTSMixin`，则对该节点调用 `distributed_sync`，而不再对其套用默认参数/buffer 广播（由自定义逻辑负责一致性）。

**类级扩展示例**（在子模块上混入并实现；`submit` 的 `dependencies` 须能解析到该实例）：

```python
import torch
import torch.nn as nn

from msmodelslim.utils.distributed.task_scheduler import DTSMixin


class MyLayer(nn.Module, DTSMixin):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(1))

    def distributed_sync(self, record, sync_ctx):
        # 1) 需要时可直接复用默认同步（参数/缓冲区广播）
        DTSMixin.default_state_sync(record, sync_ctx, module=self)

        # 2) 或者自行做集合通信（注意：所有 rank 上的调用顺序必须一致）
        # DTSMixin.broadcast_tensor(self.scale, src=record.executor_rank)
```

多卡下 **executor（owner）** 如何选取：若 `DPLayerWiseRunner` 注入了共享任务队列，则各 rank **抢占**任务索引；否则在同一 wave 内按 **任务下标 `i` 对 `world_size` 取模** 静态指定 owner。`run()` 开始多卡执行时会打 **INFO** 日志说明当前采用的是哪一种策略，便于对照日志与算力分布。

### 内部任务对象：`Task`（内部规格 + 本地函数对象）

为兼顾“对外进程池风格”与“内部调度/同步所需的最小信息”，DTS 内部使用 `Task` 作为真正的调度单元：

* **内部 task spec**：只承载调度/同步需要的字段（`task_id/dependencies/fn/args/kwargs/parallel` 等）。
* **`sync_fn`**：本地函数对象；在 `submit(...)` 时与内部 spec 组合成内部 `Task`。

因此在业务侧调用上体现为：

* `scheduler.submit(fn, args=..., kwargs=..., dependencies=..., sync_fn=..., parallel=...)`：由 DTS 在本地将这些信息组合成内部 `Task`；

`dependencies` 的语义是「这些路径上的模块参与冲突判断与默认同步解析」，而非通用 DAG 边表。冲突判定在**字符串相等或前缀包含关系**（父子路径）时都会切分 wave；分波逻辑见 `msmodelslim.utils.distributed.task_scheduler` 中 `DistributedTaskScheduler`（门面）与 `backend/wave.py` 中单波次调度实现。

### 任务提交与执行

典型调用形态：

```python
with DistributedTaskScheduler(model=model) as scheduler:
    scheduler.submit(fn, args=(arg1, arg2), kwargs={"k": v}, dependencies=[...], sync_fn=sync_fn, parallel=True)
    ...
    records = scheduler.run()
```

* `submit`：按依赖冲突规则将任务放入某一 **wave** 的队列。
* `run()`：依次执行各 wave；wave 内并行执行该 wave 的任务，执行时直接调用 `fn(*args, **kwargs)`；之后进入同步阶段，将 owner 上的状态对齐到其他 rank（默认调用依赖模块的 `DTSMixin.distributed_sync()`；若未实现则回退到默认同步函数，或使用 `sync_fn` 覆盖）。`run()` 返回 `List[TaskExecutionRecord]`，顺序与 `submit` 提交顺序一致。

### 基本用法示例（摘自现有 Processor）

`LinearQuantProcessor` 在共享层上对 data-free 的 `weight_quantizer` 进行**提前生成（materialize）**时，将候选层收集后提交给 DTS，避免在 Processor 内手写多 rank 调度：

```python
        with DistributedTaskScheduler(
            model=self.model,
        ) as scheduler:
            for name in candidates:
                # 业务上下文通过闭包捕获：例如 self.model / dist rank 等
                def _fn(module_name=name):
                    return _shared_data_free_weight_forward_worker(module_name)

                scheduler.submit(
                    _fn,
                    dependencies=[f"{name}.weight_quantizer"],
                )
            records = scheduler.run()
            # records 顺序与 submit 一致，可按 index 对齐 candidates
```

开发者可参考同一文件中的 `_materialize_shared_data_free_weights` 与任务拆分逻辑，将自己的「可并行子任务」改造为 `submit(fn, args=..., kwargs=..., dependencies=...)`。

### 可跳转参考链接

- DTS 调度门面：[scheduler.py](../../../msmodelslim/utils/distributed/task_scheduler/scheduler.py) · [wave backend](../../../msmodelslim/utils/distributed/task_scheduler/backend/wave.py)
- 任务拆分参考（shared data-free 权重）：[msmodelslim/processor/quant/linear.py](../../../msmodelslim/processor/quant/linear.py)
- 多进程默认同步用例：[test/cases/utils/distributed/test_dts_default_sync_multiprocess.py](../../../test/cases/utils/distributed/test_dts_default_sync_multiprocess.py)
- 性能日志契约用例：[test/cases/utils/distributed/test_dts_performance.py](../../../test/cases/utils/distributed/test_dts_performance.py)

### 语义等价

* **单卡（`world_size == 1`）**：DTS 仍走同一套 `with / submit / run` 流程，无跨 rank 同步开销，结果应与「不用 DTS、直接顺序调用 worker 逻辑」一致（在实现无竞态的前提下）。
* **多卡 DP**：与「所有 rank 重复执行同一串行循环」相比，DTS 可能将不同任务分配到不同 rank 执行，但通过**同步阶段**（默认模块参数/buffer 从 owner 广播，或自定义 `sync_fn`）保证**各 rank 最终模型状态一致**。若算法依赖**全局顺序敏感**的非交换操作，需谨慎划分任务或增加 wave，使依赖通过 `dependencies` 正确反映。

## DP vs EP

### EP 运行模型（概念）

* **数据并行（DP）**：各 rank **完整副本** + 校准数据分片；目标是**状态一致**。
* **专家并行（EP）**：不同 rank 可能只持有**部分专家权重**；前向时各 rank 计算的子图范围、激活路径与 DP 不完全相同。若仍使用「全图、全专家」的 Processor 遍历方式，会出现未激活专家、路径不一致等问题。

### 语义冲突与同步边界（图例）

EP 可降低单卡显存（每 rank 不必持有全部专家），但与 DP 的核心假设——**各 rank 持有相同、完整的模型副本**——相冲突：此时**不应**对「仅本 rank 持有的专家子树」进行跨 rank 的 DP 式同步。可通过模块标记区分 **DP shared** 与 **EP local**：

```text
+--------------------------------------------------------------------------------+
| EP vs DP: sync boundary (sketch)                                               |
|                                                                                |
|  +-----------------------------+      +-----------------------------+          |
|  | Rank 0                      |      | Rank 1                      |          |
|  | DP: Attn / Norm / ...       |      | DP: Attn / Norm / ...       |          |
|  | (same topology)             |      | (same topology)             |          |
|  | EP: MoE experts (local)     |      | EP: MoE experts (local)     |          |
|  | experts[0..k) on this rank  |      | experts[k..2k) on this rank |          |
|  +-----------------------------+      +-----------------------------+          |
|                                                                                |
|  Sync DP-shared modules only; do NOT DP-sync EP expert subtrees across ranks   |
+--------------------------------------------------------------------------------+
```

要点：

* **冲突根源**：不同 rank 持有不同的专家子树，**全副本一致**的 DP 假设不再成立。
* **同步边界**：`DistHelper` 等对 **shared** 模块的同步，只应覆盖**各 rank 同构**的部分（如 Attn、Norm、shared experts、gate 等）；EP 路由专家上的统计/任务按**本 rank 本地语义**处理，不强行 all_reduce 成「全局一份」。
* **适配职责**：Processor 仍按标准 DP **算法语义**编写；EP 下「谁该同步、谁该本地」由 **adapter + 模块标记**与接口约定共同完成。

### 任务裁剪（先抽象，再落到 MoE）

**任务裁剪**指：在 **model adapter**（或等价层）将「算法在**理想全拓扑**下会生成的逻辑任务集合」缩小为「与**当前 rank 上实际 `nn.Module` 树**一致、可执行的任务集合」。纯 DP 下二者常相同；EP 下若不裁剪，会向下游 Processor / DTS 下发**本 rank 不存在的模块路径**，引发错误或无效同步。

#### 抽象图例：从全量任务到本 rank 子集

```text
+--------------------------------------------------------------------------------+
| Task crop (abstract): full task set T  ->  f(rank, meta)  ->  subset T_rank    |
|   EP: weights differ by rank; adapter only emits paths present in local module  |
|   Processor consumes T_rank; public algorithm API signature unchanged           |
+--------------------------------------------------------------------------------+
```

要点：**裁剪是集合上的限制**，不改变「单层算法怎么做」，只改变「对哪些模块名生成任务」。

#### 具体到 MoE：仅下发本 rank 可见专家（图例）

在 MoE 层，裁剪表现为：**routed experts** 只枚举**本 rank 持有的下标区间**；**shared experts / gate** 等仍在各 rank 同构下发。

```text
+--------------------------------------------------------------------------------+
| MoE under EP: per-rank tasks (routed experts + shared / gate)                  |
|                                                                                |
|  +-----------------------------+      +-----------------------------+          |
|  | Rank 0                      |      | Rank 1                      |          |
|  | experts [0 .. local)        |      | experts [local .. 2*local)  |          |
|  | emit experts.i.* on range   |      | emit experts.i.* on range   |          |
|  | + shared_experts / gate     |      | + shared_experts / gate     |          |
|  +-----------------------------+      +-----------------------------+          |
|                                                                                |
|  Adapter trims global list -> executable paths on this rank (no missing mods) |
+--------------------------------------------------------------------------------+
```

#### 代码片段示例：如何计算区间并裁剪任务

以下摘自 `DeepSeekV3` 的 QuaRot 适配（`msmodelslim/model/deepseek_v3/quarot.py`），展示**先计算本 rank 专家区间**，再在构造**融合映射**与**旋转映射**时只遍历该区间；**shared** 路径单独追加，不受 EP 区间限制。

**1. 本 rank 专家下标区间**（未初始化分布式时退化为 `[0, E)`，等价纯 DP 全量）：

```python
def _get_expert_range(n_routed_experts):
    """Get the expert range for current rank in EP mode.

    In EP (Expert Parallelism) distributed mode, each rank only has part of the experts.
    This function returns the range of expert indices that belong to the current rank.

    Args:
        n_routed_experts: Total number of routed experts

    Returns:
        Tuple of (experts_start_idx, experts_end_idx)
    """
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        n_local_experts = n_routed_experts // world_size
        experts_start_idx = rank * n_local_experts
        experts_end_idx = experts_start_idx + n_local_experts
        return experts_start_idx, experts_end_idx
    return 0, n_routed_experts
```

**2. `get_ln_fuse_map`**：MoE 层 `post_attention_layernorm` 后的线性列表仅包含 `range(experts_start_idx, experts_end_idx)` 内 expert 的 `gate_proj`/`up_proj`，再**追加** `shared_experts` 与 `gate`：

```python
            # Get expert range for current rank in EP mode
            experts_start_idx, experts_end_idx = _get_expert_range(config.n_routed_experts)
            # routed experts
            ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] = [
                f"model.layers.{layer_idx}.mlp.experts.{i}.{proj}"
                for proj in ["gate_proj", "up_proj"]
                for i in range(experts_start_idx, experts_end_idx)
            ]
            # shared experts
            ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] += [
                f"model.layers.{layer_idx}.mlp.shared_experts.{proj}"
                for proj in ["gate_proj", "up_proj"]
            ]
            # expert gate
            ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] += [
                f"model.layers.{layer_idx}.mlp.gate"
            ]
```

**3. `get_rotate_map`**：对 routed experts 仅在 `for i in range(experts_start_idx, experts_end_idx)` 上注册旋转；**shared_experts** 与 **gate** 仍逐路径写满（各 rank 一致）：

```python
            # Get expert range for current rank in EP mode
            experts_start_idx, experts_end_idx = _get_expert_range(config.n_routed_experts)
            for i in range(experts_start_idx, experts_end_idx):
                right_rot[f"model.layers.{layer_idx}.mlp.experts.{i}.gate_proj"] = rot
                right_rot[f"model.layers.{layer_idx}.mlp.experts.{i}.up_proj"] = rot
                left_rot[f"model.layers.{layer_idx}.mlp.experts.{i}.down_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.shared_experts.gate_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.shared_experts.up_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.mlp.shared_experts.down_proj"] = rot
            right_rot[f"model.layers.{layer_idx}.mlp.gate"] = rot
```

任务裁剪可概括为：先做**区间计算**，再在生成任务列表/字典时将 `experts.{i}` 的循环限制在该区间内，并对 **DP 共享模块**单独追加。通用 Processor 无需复制上述逻辑；新 EP 模型在**本模型 adapter / QuaRot（或其它）接口实现**中按同样模式扩展即可。EP 场景下常配合 `DistributedTaskScheduler.set_global_disable_parallel(True)`（见下节 `init_model` 示例），避免 DTS 对「非全 rank 同构」的专家子树误用 DP 同步语义。

### 职能边界

| 侧                  | 职责                                                                                                                                                                                   |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Processor / 算法** | 在**标准 DP 假设**下实现：分片校准、统计同步、确定性写回；**不**负责将 EP 拓扑硬编码进通用算法。                                                                                                                             |
| **Model adapter**  | 针对 EP 模型做**任务裁剪**（按专家区间缩小接口下发的模块集合）、**遍历裁剪**（只遍历本 rank 存在的子树），初始化时设置分布式相关字段；必要时调用 `DistributedTaskScheduler.set_global_disable_parallel(...)`，避免 DTS 的 shared 任务调度与 EP 权重分片语义冲突。 |

例如 DeepSeek V3 adapter 在 `init_model` 中根据 `world_size` 与专家数决定是否关闭全局并行调度：

```python
    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        n_routed_experts = getattr(self.config, "n_routed_experts", 0)
        DistributedTaskScheduler.set_global_disable_parallel(
            bool(world_size > 1 and n_routed_experts and n_routed_experts >= world_size)
        )
```

算法 Processor 只处理标准 DP 语义下的正确性与效率；EP 由 model adapter 与框架协同（任务裁剪、全局开关等）处理。新增 Processor 时，优先保证 DP 多卡正确性，再在具体 EP 模型上由 adapter 做 `_get_expert_range` 级裁剪与验证。DeepSeek V3 / V3.2、GLM5 等场景中 QuaRot 映射任务的裁剪可参考 `msmodelslim/model/deepseek_v3/quarot.py`、`msmodelslim/model/glm_5/quarot.py` 等实现。