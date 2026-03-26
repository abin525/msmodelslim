# 分布式任务调度器（DistributedTaskScheduler）开发者文档

本文面向 **msModelSlim 开发/维护人员**，说明分布式任务调度器的设计目标、核心抽象、运行语义以及首个落地场景（共享 Linear + data-free SSZ）。

## 1. 背景与目标

在多卡 `torch.distributed`（DP）量化中，经常出现如下模式：

- **任务执行**：某一批「可并行」的子任务（如模块 forward、权重量化物化等）需要在多 rank 上分摊。
- **结果对齐**：任务执行后，需要用集合通信把权威结果同步到所有 rank，保证模型状态一致。

本仓库将这类流程抽象为通用组件，提供统一的 `with / submit / run` 调用方式，让业务侧只关心：

- 任务是什么（`TaskDescriptor`）
- 本地如何执行（`worker_fn`）
- 如何同步（可选 `task.sync_fn`，否则走默认同步）

### 支持范围与约束（现状）

- **仅支持**：单卡（`world_size==1`）或 DP（`torch.distributed` 多 rank）。
- **不支持**：EP（专家并行）等“不同 rank 上模块拓扑不一致”的场景（调度器不再通过 `DistHelper` 做可执行性判定）。

## 2. 文件与入口

- 核心实现：`msmodelslim/core/runner/distributed_task_scheduler.py`
- Runner 注入共享队列：`msmodelslim/core/runner/dp_layer_wise_runner.py`
- 首个落地业务：`msmodelslim/processor/quant/linear.py`
- 典型落地业务（QuaRot）：`msmodelslim/processor/quarot/offline_quarot/quarot.py`
- 单测：`test/cases/core/runner/test_wave_distributed_task_scheduler.py`

## 3. 核心抽象

### 3.1 TaskDescriptor（必须可序列化）

`TaskDescriptor` 代表一条可调度任务（建议保持 picklable）：

- `task_id`：全局唯一 id
- `task_type`：任务类型字符串（便于日志、统计与扩展）
- `payload`：业务负载（如模块名、参数等）
- `dependencies`：依赖的模块路径列表（字符串），用于：
  - Wave 分波冲突检测
  - 默认同步阶段定位模块（`model.get_submodule(dep)`）
- `sync_fn`（可选）：task-level 同步函数（最高优先级）

### 3.2 worker_fn（本地执行函数）

构造调度器时注入：

```python
def worker_fn(task: TaskDescriptor, exec_context: dict) -> Any:
    model = exec_context["model"]
    rank = exec_context["rank"]
    world_size = exec_context["world_size"]
    ...
```

说明：

- **只在本 rank 进程内执行**，不跨进程传递，因此不要求 picklable。
- 通过 `exec_context` 获取通用上下文，避免业务侧各自维护 distributed 运行时信息。

### 3.3 同步分发（task.sync_fn > instance > registry > default）

同步阶段在所有 rank 上按 **同样顺序** 调用，保证集合通信顺序一致。优先级为：

1. `task.sync_fn`（若提供）
2. 模块实例的 `__distributed_sync__`（若存在且可调用）
3. `ModuleSyncRegistry.register_type(...)` 注册的类级同步函数
4. 默认同步（当前默认实现：按 owner rank 同步模块的直接参数/缓冲区，`recurse=False`）

## 4. 两个调度器类：Impl 与 Wave（对外统一名）

当前实现提供两层抽象：

### 4.1 `DistributedTaskSchedulerImpl`（内部实现）

- 负责实际的 **任务分发 / 执行 / 同步**。
- DP-only：所有任务都视为 shared。
- 分配策略：
  - 有共享队列：rank0 投递任务 index，所有 rank `get()` 抢占执行
  - 无共享队列：按 `idx % world_size` 指派 owner 执行

### 4.2 `DistributedTaskScheduler`（对外：Wave 分波调度器）

- 对外统一使用 `DistributedTaskScheduler`
- 内部维护多个 `DistributedTaskSchedulerImpl`（称为 wave）
- 分波规则：新任务仅与「当前 wave」累计的 `dependencies` 集合比较，有交集则开新 wave

## 5. 并行开关：disable_parallel

调度器提供 `disable_parallel`（默认 `False`）：

- `disable_parallel=False`（默认）：shared 任务 **owner-only 执行**，并在同步阶段对齐到其他 rank
- `disable_parallel=True`：shared 任务在 **所有 rank 执行**，并 **跳过同步阶段**

用途：

- 为了对照/调试/验证某些算法在“全 rank 本地执行”语义下的行为（例如异常值抑制/旋转等）。

## 6. 首个落地：共享 Linear + data-free SSZ

落地入口：`msmodelslim/processor/quant/linear.py` 中的 `LinearQuantProcessor`。

目标：

- 对共享 Linear 的 **data-free** 权重量化进行并行物化（含 SSZ 场景），避免重复计算。
- 在 owner-only 执行后，通过集合通信让所有 rank 获得一致的量化状态。

### 6.1 SSZ 的两阶段思路（概念层）

- **Phase1（计算）**：对候选集合做 forward 物化（owner-only 或队列抢占），产出“权威量化状态”
- **Phase2（同步）**：按确定性顺序将权威状态同步到所有 rank（由 `sync_fn` 或默认同步策略完成）

### 6.2 常用环境变量（调试/对照）

- `MSMODELSLIM_LOG_LEVEL`: `info`/`debug`（全局）
- `MSMODELSLIM_NUM_HIDDEN_LAYERS`: 减层调试

## 7. 测试与回归建议

- 单卡/多卡一致性：同一任务集在 DP 下满足 owner-only + sync 语义。
- `sync_fn` 覆盖优先级回归：`task.sync_fn` 优先于 registry/default。
- `disable_parallel=True` 行为：全 rank 执行且跳过同步。

对应 UT 见：`test/cases/core/runner/test_wave_distributed_task_scheduler.py`

---

*本文档由历史设计计划与 SSZ 场景设计合并整理，并以当前代码行为为准。*
