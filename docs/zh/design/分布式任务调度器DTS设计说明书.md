# 分布式任务调度器（DTS）设计说明书

## 背景与目标

在 DP（`torch.distributed`）场景下，很多量化/校准逻辑可以拆成多个彼此独立的小任务。若所有 rank 顺序执行同一串行循环，会造成重复计算与整体耗时增长。DTS（DistributedTaskScheduler）将流程抽象为：

- **提交**：业务侧以接近进程池的形式提交任务
- **执行**：多 rank 仅由一个 owner rank 执行任务
- **同步**：将 owner rank 的结果（通常是模块状态）对齐到其他 rank，确保最终模型状态一致

该设计的核心目标是：

- **接口简单**：业务侧只需 `with / submit / run`
- **结果可对齐**：`run()` 返回 records **按 `submit_index` 升序稳定排序**
- **同步可扩展**：支持任务级 `sync_fn` 与模块级 `DTSMixin.distributed_sync()`

## 适用范围与约束

- **仅支持 DP 语义**：各 rank 持有同构完整模型副本；DTS 的默认同步以“模块状态一致”为前提
- **不解决通用 DAG 调度**：`dependencies` 仅用于 wave 冲突检测与同步定位，不是通用依赖边表
- **并行开关**：`disable_parallel=True` 时，每个 rank 可独立执行（常用于不需要跨 rank 对齐的流程）

## 外部接口

### 提交接口（进程池风格）

业务侧使用：

```python
scheduler.submit(fn, /, *args, dependencies=None, sync_fn=None, **kwargs) -> None
```

- **`fn(*args, **kwargs)`**：执行函数，不再注入 `exec_ctx`；需要的 `model/rank/world_size` 通过闭包或 `functools.partial` 捕获
- **`dependencies: List[str]`**：模块路径列表（`model.get_submodule(path)`），用于：
  - wave 冲突检测
  - 同步阶段定位需要同步的模块实例
- **`sync_fn(record, sync_ctx)`**：任务级同步覆盖（优先级最高）

### `run()` 返回值与对齐键

`run()` 返回 `List[TaskExecutionRecord]`，并保证：

- **按 `submit_index` 升序稳定排序**
- `submit_index` 为 DTS 内部生成的全局单调递增序号（用于业务侧对齐提交顺序）
- `task_id` 为内部生成的调试标识（不建议作为业务 key）

## wave 冲突模型

为避免同步阶段出现互相覆盖/竞态，DTS 将任务按依赖冲突拆分为多个 wave：

- 同一 wave 内：任务可并行执行（owner rank 抢占）
- 不同 wave 间：严格串行执行（Wave 0 → Wave 1 → ...）

冲突判定为：若新任务 `dependencies` 与“当前 wave 的依赖合集”存在冲突（含前缀冲突，如 `a.b` 与 `a`），则新任务进入下一 wave。

## 执行模型（多 rank）

### owner rank 选择

当 `world_size > 1` 且 `disable_parallel=False`：

- 若注入了共享任务队列：由各 rank 抢占 task index；rank0 负责入队与哨兵
- 若未注入队列：按 `task_index % world_size` 轮询指定 owner

为避免跨 rank 行为不一致，DTS 会对各 rank 的 submit 数量做一致性检查（`all_gather_object`）。

## 同步协议

同步阶段按任务提交顺序逐条执行，确保所有 rank 的集合通信顺序一致。同步优先级为：

1. **任务级 `sync_fn`**
2. **模块级 `DTSMixin.distributed_sync()`**
3. **默认同步 `_default_module_state_sync`**：owner rank 广播模块的直接参数与缓冲区（`recurse=False`）

### 模块级同步：`DTSMixin`

当某个模块需要自定义同步逻辑时，可混入 `DTSMixin` 并实现：

- `distributed_sync(self, record, sync_ctx) -> None`

同时该抽象类提供若干常用的静态工具方法（便于“快速同步”）：

- `DTSMixin.default_state_sync(...)`：直接复用 DTS 默认同步
- `DTSMixin.broadcast_tensor(tensor, src)`：广播张量（含 CPU 张量后端兼容处理）

## 性能观测

每个任务会记录：

- `exec_time_s`：执行耗时（以 executor rank 统计，并在多 rank 下合并）
- `sync_time_s`：同步耗时（本 rank 统计）

`run()` 末尾会打印汇总：`total_exec_s / total_sync_s / exec_over_sync`。当 `exec_over_sync <= 1` 时，说明同步开销占比过高，通常不适合使用 DTS 并行。

