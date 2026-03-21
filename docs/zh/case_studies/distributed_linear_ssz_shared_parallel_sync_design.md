# 分布式共享 Linear + Data-free SSZ：任务并行与模型同步（特性设计）

本文说明多卡场景下 **共享模块 + `WeightPerChannelSsz`** 物化的设计目标、两阶段流水线与配置项。实现入口见 `msmodelslim/processor/quant/linear.py`（`LinearQuantProcessor._materialize_shared_data_free_weights`）、`DPLayerWiseRunner` 中的进程间任务队列注入。性能指标与样例日志见同目录 [distributed_linear_ssz_shared_broadcast_perf.md](./distributed_linear_ssz_shared_broadcast_perf.md)。

## 1. 问题与目标

在 **共享 `Linear` + data-free 权重量化** 时，SSZ 需要在各 rank 上得到 **一致的量化状态**（scale、offset 等）。若每个 rank 对同一共享权重重复做完整 SSZ forward，计算浪费；若仅单 rank 计算，又必须通过可靠的跨进程通信对齐状态。本特性在 **NPU + HCCL** 等环境下，采用 **纯张量 `dist.broadcast`** 同步状态（避免 `broadcast_object_list` 与 HCCL 混用带来的不稳定路径），并在保证 **确定性顺序** 的前提下提升多卡利用率。

## 2. 核心思路：任务并行 + 模型同步

| 维度 | 含义 | 在本特性中的体现 |
|------|------|------------------|
| **任务并行** | 将「由谁执行哪个 SSZ 的首次 forward」拆到多卡，减少单 rank 串行堆积 | **Phase1**：仅 **owner rank**（或从队列抢到任务的 rank）对某个 SSZ 执行 `forward`；非 SSZ 的 data-free 模块在各 rank **本地** forward。可选 **`multiprocessing.Queue`**（`DPLayerWiseRunner` 在 `spawn` 前创建）对 SSZ 任务 id **多进程抢跑**；无队列时由 **`MSMODELSLIM_SSZ_SHARED_OWNER_STRATEGY`** 选择 **`round_robin`** 或 **`shared_queue`**（仅对 SSZ 子列表均衡分配）。 |
| **模型同步** | 计算完成后，用集合通信把「权威量化张量」对齐到全 rank | **Phase2**：按 **固定模块顺序** 对每个 SSZ 调用 **`dist.broadcast`**（元数据头 + scale/offset/storage 等），非 owner 侧 `load_quantized_from_broadcast_tensors`；阶段间使用 **`dist.barrier()`** 保证「Phase1 全员完成后再播」。 |

概括：**先并行分摊 SSZ 计算任务，再按一致顺序做张量级 broadcast**，既避免重复算，又满足分布式状态一致。

## 3. 两阶段流水线（默认并行路径）

1. **Phase1（计算）**  
   - **非 SSZ** 共享 data-free：各 rank **独立** forward（确定性）。  
   - **SSZ**：  
     - **队列路径**（存在由 `DPLayerWiseRunner` 注入的 `work_queue`）：先完成非 SSZ → `barrier` → rank0 向队列投递 SSZ 索引，各 rank `get()` 抢任务；完成后 `dist.all_gather_object` 汇总 **模块名 → owner_rank**，得到全局 `_owner_map`。  
     - **非队列路径**：根据策略构建 `_owner_map`，各 rank 仅执行本 rank 负责的 SSZ forward。  

2. **Barrier**  
   全 rank 在 Phase1 对齐后再进入 Phase2（见性能文档中 `barrier_after_phase1_ms` 与负载不均的讨论）。

3. **Phase2（模型同步）**  
   按排序后的候选顺序遍历 SSZ，使用 `_owner_map[name]` 作为 `broadcast` 的 `src`，将量化相关张量从 owner 同步到所有 rank（HCCL 下保证张量 **contiguous**）。

## 4. 参考路径与调试

- **`MSMODELSLIM_SSZ_SHARED_SERIAL=1`**：各 rank 对共享 SSZ **各自完整 forward**，**不进行**跨 rank broadcast，语义对齐「并行优化前」，用于与默认路径做 **`mstool cmp`** 对照。  
- **`MSMODELSLIM_NUM_HIDDEN_LAYERS`**：加载前覆盖层数，便于减层量化与快速验证。  
- 详细日志（含 profile）：**`MSMODELSLIM_LOG_LEVEL=debug`**（见 `msmodelslim.utils.config`）。

## 5. 环境变量小结

| 变量 | 作用 |
|------|------|
| `MSMODELSLIM_SSZ_SHARED_SERIAL` | 串行参考路径（无跨 rank broadcast） |
| `MSMODELSLIM_SSZ_SHARED_OWNER_STRATEGY` | `round_robin`（默认）或 `shared_queue`（仅 SSZ 列表的 FIFO 按轮分发） |
| `MSMODELSLIM_NUM_HIDDEN_LAYERS` | 减层调试 |
| `MSMODELSLIM_LOG_LEVEL` | `info`/`debug` 等，用于 SSZ 时序与 profile |

## 6. 设计取舍说明

- **队列抢任务**：在 `torch.distributed` 同步语义下，更接近 **确定性** 的多 worker 从队列取任务；与「哪张卡空闲谁先拉下一个任务」的完全异步调度不同，代码注释中另有说明。  
- **正确性**：Phase2 仍按 **全局一致顺序** 调用 `broadcast`，保证各 rank 在同一序列上参与集合通信。  
- **与性能观测的关系**：轮询 owner 与真实算力不匹配时，Phase1 结束时刻的 straggler 会放大 barrier 等待；`shared_queue` 策略或队列路径有助于改善 **仅 SSZ 子列表** 上的分配均衡，详见性能文档。

---

*文档与实现随分支演进，若行为以源码与 MR 描述为准。*
