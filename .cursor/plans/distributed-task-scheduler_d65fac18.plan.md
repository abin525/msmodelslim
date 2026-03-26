---
name: distributed-task-scheduler
overview: 将 SSZ 的并行执行与同步能力抽象为通用分布式任务调度器，采用 with/submit/run 统一单卡与多卡使用方式，并支持 task-level 自定义同步策略。
todos:
  - id: add-scheduler-core
    content: 新增调度核心抽象（TaskDescriptor、Scheduler级 worker_fn、task-level sync_fn）
    status: completed
  - id: wire-runner-queue-context
    content: 将 work_queue 从 linear 私有注入改为 runner 级通用上下文注入
    status: completed
  - id: migrate-ssz-example
    content: 把 linear SSZ 迁移到 scheduler，保持现有并行性能路径
    status: completed
  - id: implement-default-sync
    content: 实现默认同步分发（类级->全局默认）并支持 task-level sync_fn 覆盖
    status: completed
  - id: add-tests-and-regression
    content: 补充单卡/多卡一致性、sync_fn 覆盖优先级与 SSZ 回归测试
    status: completed
isProject: false
---

# 分布式任务并行调度器落地计划

## 目标

把当前 SSZ 场景中的“任务分发 + 执行 + 同步”沉淀成通用基础组件，供后续模块复用，并满足：

- 单卡/多卡统一调用方式
- 任务执行与同步策略解耦
- 默认同步可用，复杂任务可自定义同步

## 现状可复用能力

- 队列注入与分布式 worker 生命周期：`[msmodelslim/core/runner/dp_layer_wise_runner.py](msmodelslim/core/runner/dp_layer_wise_runner.py)`
- SSZ 两阶段执行与同步样例：`[msmodelslim/processor/quant/linear.py](msmodelslim/processor/quant/linear.py)`
- SSZ 状态恢复能力：`[msmodelslim/core/quantizer/impl/ssz.py](msmodelslim/core/quantizer/impl/ssz.py)`

## 核心抽象

在 `msmodelslim/core/runner/distributed_task_scheduler.py` 新增：

- `TaskDescriptor`（必须 picklable）
  - `task_id`、`task_type`、`payload`
  - `dependencies`：依赖节点路径列表（字符串路径）
  - `sync_fn`（可选）：task-level 同步函数（用于细粒度同步控制）
- `worker_fn`（创建 Scheduler 时注入）
  - 形态：`worker_fn(task, exec_context) -> TaskResult`
  - 作用：本 rank 执行任务的载体
  - 约束：不跨进程传递，不要求 picklable
- `DefaultTaskSyncFn`
  - 当 `task.sync_fn` 缺省时生效
  - 通过模块同步注册表派发：类级同步函数 -> 全局默认同步函数

## 运行流程（with/submit/run）

统一以进程池风格使用：

```python
with DistributedTaskScheduler(context=ctx, worker_fn=worker_fn) as scheduler:
    scheduler.submit(task_a)
    scheduler.submit(task_b)
    results = scheduler.run()
```

- `with`：管理调度生命周期
- `submit`：仅提交 `TaskDescriptor`
- `run`：执行 + 同步（单卡/多卡同入口）

## 多卡执行分流规则（Exactly-once + EP 约束）

对每个任务计算 `eligible_count`（满足 `can_execute_on_rank` 的 rank 数量）：

- `eligible_count == 0`：非法任务，阶段A fail-fast
- `eligible_count == 1`：owner-only 执行（不入共享队列）
- `eligible_count == world_size`：全 rank 可执行，进入共享队列抢跑
  - 仅 `rank0` 入队一次
  - 记录实际执行 rank，供同步阶段选择权威来源

说明：若出现 `1 < eligible_count < world_size`，需显式断言或补充策略，不允许静默退化。

## 同步策略

- 优先 `task.sync_fn`（task-level 自定义同步）
- 未提供时走 `DefaultTaskSyncFn`（类级注册 -> 全局默认）
- 同步函数在所有 rank 上按相同顺序调用，保证集合通信顺序一致
- 对任务多样性（如状态更新、参数替换、模块重构等）不做固定枚举绑定，统一通过 `sync_fn` 扩展

## SSZ 首个接入

将 `linear.py` 现有 SSZ 路径迁移到 scheduler：

- 保留当前性能路径（owner/queue + 两阶段）
- SSZ 通过 task-level 或类级同步函数复用 `_broadcast_ssz_quantizer_state` 与 `load_quantized_from_broadcast_tensors`
- 现有环境变量策略保持兼容

## 验证与回归

- 单卡与多卡一致性（同任务集）
- `task.sync_fn` 覆盖优先级回归
- 默认同步分发（类级->默认）回归
- SSZ 新旧路径对齐（含 `mstool cmp`）

## 实施顺序

1. 落地 `DistributedTaskScheduler` 基础接口（with/submit/run + worker_fn）
2. 接入 runner 级 queue/context 注入
3. 实现同步分发框架（task.sync_fn 优先 + 默认分发）
4. 迁移 SSZ 到 scheduler 并保持行为一致
5. 补测试与性能/一致性回归

## 风险与约束

- 任务同步必须保证全 rank 同序调用，避免集合通信错序
- 默认同步只覆盖通用场景，复杂任务需显式提供 `task.sync_fn`
- 对象级元数据广播与张量广播混用时需严格控制边界，避免后端不稳定路径

