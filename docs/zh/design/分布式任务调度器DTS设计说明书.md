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
- **任务级并行标志**：`submit(..., parallel=...)` 与分波、波次实现类选择相关；详见下文「三级并行控制」

## 外部接口

### 提交接口（进程池风格）

业务侧使用：

```python
scheduler.submit(
    fn,
    /,
    *,
    args: Tuple[Any, ...] = (),
    kwargs: Optional[Dict[str, Any]] = None,
    dependencies: Optional[List[str]] = None,
    sync_fn: Optional[Callable[[TaskExecutionRecord, TaskSyncContext], Any]] = None,
    parallel: bool = True,
) -> None
```

- **`fn: Callable[..., Any]`**：执行函数，不再注入 `exec_ctx`；需要的 `model/rank/world_size` 通过闭包或 `functools.partial` 捕获
- **`args: Tuple[Any, ...] = ()`**：显式位置参数，最终以 `fn(*args, **kwargs)` 形式调用
- **`kwargs: Optional[Dict[str, Any]] = None`**：显式关键字参数，`None` 等价于空字典
- **`dependencies: Optional[List[str]] = None`**：模块路径列表（`model.get_submodule(path)`），用于：
  - wave 冲突检测
  - 同步阶段定位需要同步的模块实例
- **`sync_fn: Optional[Callable[[TaskExecutionRecord, TaskSyncContext], Any]] = None`**：任务级同步覆盖（优先级最高）
- **`parallel: bool = True`**：任务级并行意图。其“生效值”受调度器/全局开关规范化后用于分波与执行类选择：
  - `effective_local_only = scheduler.disable_parallel or scheduler.get_global_disable_parallel() or (not parallel)`
  - `inner_parallel = not effective_local_only`
  - 当 `inner_parallel` 与当前 wave 不一致时，即使依赖无冲突也会新开 wave

常见调用示例：

```python
# 默认：可跨 rank 并行
scheduler.submit(fn_a, data, dependencies=["model.layers.0"], parallel=True)

# 强制本地全 rank 执行（不走 owner/队列并行）
scheduler.submit(fn_b, data, dependencies=["model.layers.1"], parallel=False)
```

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

此外，若新任务在规范化后的 **`parallel` 标志**与当前 wave 不一致，也必须进入下一 wave（即使依赖集合互不冲突）。

### 三级并行控制（全局 / 调度器 / 任务）

执行与分波语义由三层组合决定：

1. **全局**：`DistributedTaskScheduler.set_global_disable_parallel(val)` 设置调度器级全局开关。该开关在 `submit` 阶段参与 `effective_local_only` 计算，决定新任务落到并行波次还是本地波次。
2. **调度器级**：`DistributedTaskScheduler(..., disable_parallel=True)`。为 True 时，提交任务会先规范为本地波次语义：`effective_local_only` 恒为真，波次实现为 `_DtsSequtentialWaveScheduler`，写入 spec 的 `parallel` 为 False。
3. **任务级**：`submit(..., parallel=False)` 表示该任务在未被调度器/全局开关强制为本地的前提下，使用本地全 rank 波次并与「跨 rank 并行」任务分波。`DistributedTaskScheduler` 在分波时使用规范化值 `inner_parallel = not (disable_parallel or global_disable_parallel or (not parallel))`，同一 wave 内该值必须一致。

**单波次 façade**：`_DtsSingleWaveScheduler(model, disable_parallel=...)` 在内部构造 `_DtsSequtentialWaveScheduler` 或 `_DtsMultiRankParallelWaveScheduler`。本地波次在 `submit` 内会将 `parallel` 强制为 False，从而与默认参数 `True` 兼容。

**波次实现选择（分波调度器）**：`effective_local_only = scheduler.disable_parallel or scheduler.get_global_disable_parallel() or (not parallel)`；为真则 `_DtsSequtentialWaveScheduler`，否则 `_DtsMultiRankParallelWaveScheduler`。

## 执行模型（多 rank）

### owner rank 选择

当 `world_size > 1` 且 `disable_parallel=False`：

- 若注入了共享任务队列：由各 rank 抢占 task index；rank0 负责入队与哨兵
- 若未注入队列：按 `task_index % world_size` 轮询指定 owner

为避免跨 rank 行为不一致，DTS 会对各 rank 的 submit 数量做一致性检查（`all_gather_object`）。

**可观测性**：`run()` 进入多卡执行分支时会输出 **INFO** 级别日志 `DTS owner policy: ...`，明确当前是「队列抢占」还是「静态取模」，无需翻源码即可确认 owner 语义。

**扩展建议（若需显式控制 owner）**：默认不提供 per-task `owner_rank` 参数，以保持 API 面简单；若业务强依赖固定映射，可（1）继续依赖取模公式并在文档化任务顺序下推导 owner，或（2）在算法闭包内用 `dist.get_rank()` 自行 no-op 非目标 rank（需与 `disable_parallel`、同步语义一并设计），或（3）仅通过注入共享队列把调度策略交给 runner。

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

#### 如何在实际模块上扩展（类级实践）

1. **必须混入 `DTSMixin`**：同步阶段通过 `isinstance(module, DTSMixin)` 判断是否走自定义分支；仅定义同名方法而不继承 `DTSMixin` 时，会**静默回退**到默认参数/缓冲区同步，极易误判“已接入自定义逻辑”。
2. **多继承顺序**：典型写法为 `class MyLinear(nn.Linear, DTSMixin)`（先具体模块、后 Mixin），再实现 `distributed_sync`。`nn.Module` 子类均可按此模式扩展。
3. **与 `submit(..., dependencies=[...])` 配合**：`dependencies` 中的路径须能 `model.get_submodule(path)` 解析到该模块实例；`submit` 时即校验路径，避免拖到 `run()` 才失败。
4. **实现模板**：
   - 仅需默认行为：在 `distributed_sync` 内调用 `DTSMixin.default_state_sync(record, sync_ctx, module=self)`。
   - 组合自定义与默认：先对自定义 buffer/标量做 `broadcast_tensor` 或 `broadcast_object_list`，再调用 `default_state_sync` 覆盖参数。
   - 完全自定义：在 `distributed_sync` 内自行保证**各 rank 按相同任务顺序**发起集合通信（与任务级 `sync_fn` 要求一致）。
5. **与任务级 `sync_fn` 的关系**：同一任务若同时传 `sync_fn` 与依赖模块上的 `DTSMixin`，**仅 `sync_fn` 会执行**（优先级更高）；模块级实现用于未传 `sync_fn` 时的回退链。

## 性能观测

每个任务会记录：

- `exec_time_s`：执行耗时（以 executor rank 统计，并在多 rank 下合并）
- `sync_time_s`：同步耗时（本 rank 统计）

`run()` 末尾会打印汇总：`total_exec_s / total_sync_s / exec_over_sync`。当 `exec_over_sync <= 1` 时，说明同步开销占比过高，通常不适合使用 DTS 并行。

