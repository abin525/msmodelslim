# 分布式共享 Linear + SSZ 两阶段物化：性能观测

本文档记录 **HCCL 张量 broadcast** 路径下，共享 `Linear` 上 **data-free SSZ** 两阶段物化的墙钟时间，供 MR/PR 说明与复现对照。

## 指标含义（`MSMODELSLIM_LOG_LEVEL=info`）

日志关键字：`LinearQuantProcessor SSZ timing`

| 字段 | 含义 |
|------|------|
| `phase1_wall_ms` | **阶段一**墙钟时间：各 rank 完成本 rank 负责的 SSZ forward，以及非 SSZ 的共享 data-free forward；**不含**阶段间 `dist.barrier()`。 |
| `phase2_wall_ms` | **阶段二**墙钟时间：按固定顺序对所有 SSZ 执行 `broadcast` 同步，并包含非 owner 侧的 load。 |
| `barrier_after_phase1_ms` | 阶段一与阶段二之间的 `dist.barrier()` 耗时。该值本质是 **全 rank 在 phase1 上的同步等待**：以最慢 rank 完成本地 phase1 为准，因此会放大 **跨 rank 负载不均**。 |

说明：流水线在一次量化中可能**多次**进入共享 data-free 物化；**每进入一次、对应一批候选模块**，会输出 **一行** `SSZ timing`，因此日志中会出现多行，需按行解读，而不是「整次量化仅一对 phase1/phase2」。

### barrier 放大与「按序轮询 owner」的负载不均

当前并行路径对共享 SSZ 模块的 **owner** 采用按候选列表下标的 **轮询**（`owner_rank = idx % world_size`）。若各模块 **phase1 计算量差异大**（例如 MoE 中不同 expert 路径、不同层共享 Linear 尺寸不一），则 **快 rank 会在 barrier 上长时间等待最慢 rank**，`barrier_after_phase1_ms` 会显著高于单机 phase1 墙钟，**多卡加速比受限**。这是算法分配策略问题，而非 barrier 本身实现错误。

**观测示例（Qwen3-Next-80B-A3B-Instruct，减层 5、4×NPU、`test_config.yaml`）**：同一层内多行 `SSZ timing` 中，曾出现 `barrier_after_phase1_ms≈34545` ms（与 `phase1_wall_ms≈20991`、`phase2_wall_ms≈5396` 同批），表明该批 phase1 结束后 **最慢 rank 与最快 rank 差距极大**，同步阶段主导了该批可见耗时。

## 测试环境（示例）

| 项 | 值 |
|----|-----|
| 模型 | Qwen3-30B-A3B |
| 减层 | `MSMODELSLIM_NUM_HIDDEN_LAYERS=2`（加载时覆盖层数） |
| 量化类型 | W4A8 |
| 设备 | `npu:0,1,2,3`（`world_size=4`） |
| 并行路径 | 默认（**未**设置 `MSMODELSLIM_SSZ_SHARED_SERIAL`） |
| 记录日期 | 2026-03-21 |

## 样例数据（rank=0 日志摘录）

以下为同一次 `run-once`（`scripts/quant_2layer_mstool_compare.sh run-once`）中 **`LinearQuantProcessor SSZ timing`** 各行的数值（单位：ms）：

| # | phase1_wall_ms | phase2_wall_ms | barrier_after_phase1_ms |
|---|----------------|----------------|-------------------------|
| 1 | 39.981 | 28.175 | 7.569 |
| 2 | 5417.047 | 1300.471 | 84.590 |
| 3 | 6.815 | 13.759 | 3.744 |
| 4 | 5348.010 | 1975.912 | 180.766 |

其中 **第 2、4 行**为同一量级下的主要批次：**阶段一约 5.3–5.4 s**，**阶段二约 1.3–2.0 s**，阶段间 **barrier 约 85–181 ms**；其余行为较小候选集上的短耗时。

## 复现提示

1. 使用仓库源码：`export PYTHONPATH=<msmodelslim 仓库根目录>`，确保 `msmodelslim` 入口加载的是当前分支代码。
2. 模型路径需通过安全校验（目录属主与当前用户一致）；若环境变量 `MODEL_PATH` 指向无效路径，可显式设为本地权重目录。
3. 执行示例：  
   `MSMODELSLIM_LOG_LEVEL=info ./scripts/quant_2layer_mstool_compare.sh run-once`  
4. 在保存目录下的 `run.log` 中检索：`SSZ timing`。

## MR / PR 描述片段（可复制）

以下为便于粘贴到 Merge Request 正文的摘要：

```text
## 性能数据（共享 Linear + SSZ 两阶段，INFO 日志）

环境：Qwen3-30B-A3B，MSMODELSLIM_NUM_HIDDEN_LAYERS=2，W4A8，4×NPU（world_size=4），默认并行路径（未设 MSMODELSLIM_SSZ_SHARED_SERIAL）。

指标：phase1_wall_ms / phase2_wall_ms / barrier_after_phase1_ms（含义见 docs/zh/case_studies/distributed_linear_ssz_shared_broadcast_perf.md）。

rank=0 样例（同一次 run 内多行，每行对应一批共享模块物化）：
- 约 40 / 28 / 7.6 ms
- 约 5417 / 1300 / 85 ms（主批次之一）
- 约 6.8 / 13.8 / 3.7 ms
- 约 5348 / 1976 / 181 ms（主批次之一）

主批次量级：阶段一约 5.3–5.4 s，阶段二约 1.3–2.0 s，阶段间 barrier 约 85–181 ms。

MoE / 大差异模块场景：barrier_after_phase1_ms 可达数十秒量级（见正文「barrier 放大与负载不均」），轮询 owner 与真实算力不匹配时会限制加速效果。
```

---

*数据来自开发机单次运行，实际数值随模型、层数、候选模块数量与集群负载变化。*
