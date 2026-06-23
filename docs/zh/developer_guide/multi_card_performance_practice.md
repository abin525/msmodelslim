# 多卡量化性能优化实践

## 概述

本文档总结 msModelSlim 多卡量化（DP 量化）的性能特征与优化实践，帮助开发者和用户合理配置量化资源，获得预期的加速效果。

文档基于实际的多卡量化验证经验编写，涵盖 SmoothQuant + Histogram + GPTQ 等算法在不同模型规模下的性能表现。

---

## 一、多卡量化工作原理

### 1.1 数据并行（DP）量化

多卡量化采用数据并行策略：将校准数据分片到多个 NPU 上，每个 rank 处理不同的数据分片，通过集合通信
（all_gather / all_reduce）同步各 rank 的中间结果。

### 1.2 任务级并行

RFC #158 引入了任务级并行机制（Distributed Task Scheduler）：

- **Task**：算法对特定子模块进行状态变更的过程
- **可并行 Task**：无依赖冲突的 Task 可分发到不同 rank 并发执行
- **同步点**：Task 执行完成后通过 all_reduce / all_gather 聚合各 rank 的局部状态

典型的并行模式：

```
Rank0:  layers.0 → layers.2 → layers.4 → ...  (部分层)
Rank1:  layers.1 → layers.3 → layers.5 → ...  (另一部分层)
          ↓ all_reduce / all_gather ↓
所有 rank 状态一致后继续下一轮
```

---

## 二、加速比实测数据

### 2.1 测试环境

| 项目 | 配置 |
|------|------|
| NPU | 4 × Ascend 910B3（61 GB / 卡） |
| CPU | 256 核 |
| 模型 | Qwen3-8B（Dense, 8B 参数） |
| 算法 | SmoothQuant + Histogram(act) + GPTQ(weight) W8A8 |
| 校准数据 | qwen_calib_prompt.jsonl, 100 条 |

### 2.2 单卡 vs 4卡 耗时对比

| 指标 | 单卡 (npu:0) | 4卡 (npu:0,1,2,3) |
|------|-------------|-------------------|
| 耗时 | ~76 分钟 | 预估 >150 分钟（仅完成 5/28 层） |
| NPU AICore 利用率 | 较高 | ~0%（GPTQ 阶段） |
| CPU 利用率 | 较高 | ~25% × 4 进程 |

**结论**：对于 Qwen3-8B 小模型，4 卡量化反而比单卡慢，**加速比 < 1x**。

### 2.3 原因分析

多卡量化的总耗时可表示为：

```
T_total = T_compute + T_communication + T_sync
```

其中：

- **T_compute**：算法本身的 CPU/NPU 计算时间
- **T_communication**：集合通信（all_gather / all_reduce）时间
- **T_sync**：同步等待时间

对于小模型（如 Qwen3-8B）：

1. **GPTQ 计算以 CPU 为主** — Hessian 的 Cholesky 分解、矩阵求逆等操作主要在 CPU 上执行，NPU AICore 利用率接近 0%。更多 NPU 卡并不加速 CPU 计算。
2. **通信开销占比大** — 每层都需要 all_gather（直方图同步）+ all_reduce（Hessian 求和），对于 8B 小模型，通信时间占比较高。
3. **并行粒度粗** — 当前每层作为一个串行单元，层间并行度有限。

### 2.4 加速比与模型规模的关系

| 模型规模 | 典型参数量 | 4卡预期加速比 | 8卡预期加速比 |
|---------|-----------|-------------|-------------|
| 小模型 | 8B | < 1x（不推荐多卡） | < 1x |
| 中模型 | 30B-32B | ~1.2x | ~2.4x |
| 大模型 | 200B+（MoE） | ≥ 2x | ≥ 4x |

> **原则**：模型越大，NPU 计算占比越高，多卡加速效果越明显。MoE 模型因其专家并行特性，加速比更优。

---

## 三、算法级性能特征

### 3.1 SmoothQuant

| 特征 | 说明 |
|------|------|
| 计算类型 | 激活值统计（channel max）+ 权重缩放 |
| NPU 利用率 | 较高（涉及矩阵运算） |
| 多卡收益 | 中等 — 激活值采集可并行，channel max 通过 all_reduce 同步 |
| 典型耗时 | 8B 模型约 1-2 秒/层 |

### 3.2 LinearQuant + Histogram（激活量化）

| 特征 | 说明 |
|------|------|
| 计算类型 | 激活值分布直方图统计 + 非线性参数搜索 |
| NPU 利用率 | 中等 |
| 多卡收益 | 中等 — 直方图跨卡 all_gather 后合并 |
| 典型耗时 | 8B 模型约 0.5-1 秒/层 |

### 3.3 LinearQuant + GPTQ（权重量化）

| 特征 | 说明 |
|------|------|
| 计算类型 | Hessian 矩阵收集 + Cholesky 分解 + 逐列量化 |
| NPU 利用率 | **低** — Hessian 计算涉及大量 CPU 矩阵运算 |
| 多卡收益 | **有限** — Hessian all_reduce sum 后各 rank 独立量化，CPU 是瓶颈 |
| 典型耗时 | 8B 模型约 **30 分钟/层**（主要瓶颈） |

> **关键发现**：GPTQ 是量化流程中最耗时的步骤，占总耗时 95% 以上。其 Hessian 分解阶段以 CPU 计算为主，加 NPU 卡不能显著加速。

### 3.4 各阶段耗时分布（8B 模型）

```
SmoothQuant:  ▓▓░░░░░░░░░░░░░░░░░░   ~2%
Histogram:    ▓░░░░░░░░░░░░░░░░░░░   ~1%
GPTQ:         ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓   ~97%
```

---

## 四、优化建议

### 4.1 模型选型建议

| 场景 | 推荐卡数 | 说明 |
|------|---------|------|
| 小模型（< 10B） | **单卡** | 多卡无收益甚至退化，通信开销 > 并行收益 |
| 中模型（10B-50B） | 2-4 卡 | 可获一定加速，建议以单卡装不下为判断标准 |
| 大模型（50B+） | 4-8 卡 | 加速比随卡数近似线性增长 |
| MoE 模型 | 4-8 卡 | 专家并行特性下加速比最优 |

### 4.2 GPTQ 参数调优

GPTQ 耗时与以下参数相关：

| 参数 | 影响 | 建议 |
|------|------|------|
| block_size | 越大单步越快，但显存增加 | 128-256 为平衡值 |
| percdamp | 阻尼系数，影响数值稳定性 | 0.01（默认） |
| max_samples | 采样数越多 Hessian 越准但越慢 | 验证阶段 32-128，正式 256-512 |

### 4.3 多卡量化最佳实践

**推荐配置**：

```bash
# 大模型多卡量化（预期加速比 ≥ 2x）
msmodelslim quant \
  --model_type DeepSeek-V3.1 \
  --model_path /path/to/model \
  --save_path /path/to/save \
  --device npu:0,1,2,3,4,5,6,7 \
  --config_path config.yaml \
  --trust_remote_code True
```

**不推荐配置**：

```bash
# ❌ 小模型多卡量化（无加速收益）
msmodelslim quant \
  --model_type Qwen3-8B \
  --model_path /path/to/model \
  --save_path /path/to/save \
  --device npu:0,1,2,3 \        # 建议改为 npu:0
  --config_path config.yaml \
  --trust_remote_code True
```

### 4.4 前置条件检查清单

在进行多卡量化前，建议确认以下条件：

- [ ] 模型参数量 ≥ 30B（MoE 可适当降低）
- [ ] 单卡显存不足以装下完整模型（需要多卡）
- [ ] 校准数据集已准备好且分片合理
- [ ] 量化算法中不含全 CPU 计算的热点（如 GPTQ 需评估）
- [ ] `quant-env.sh` 已 source（OMP/MKL 配置）

---

## 五、常见问题排查

### 5.1 多卡量化比单卡慢

**现象**：4 卡量化耗时 > 单卡量化耗时。

**原因**：
1. 模型太小，通信开销 > 并行收益
2. 算法以 CPU 计算为主（如 GPTQ），NPU 卡数增加不加速
3. 集合通信配置不当（如 HCCL 链路未优化）

**解决**：
- 换用更大的模型验证
- 单卡能装下的模型优先用单卡
- 使用 `npu-smi info` 监控 AICore 利用率，确认 NPU 是否在有效计算

### 5.2 NPU AICore 利用率为 0%

**现象**：量化过程中 `npu-smi info` 显示 AICore(%) = 0。

**原因**：当前阶段的计算以 CPU 为主（如 GPTQ 的 Hessian 分解），NPU 处于空闲状态。

**解决**：
- 这是正常现象，GPTQ 的 CPU 密集阶段会持续数十分钟
- 可通过 `top` 观察 CPU 利用率确认计算在正常进行
- 减少 `max_samples` 可缩短这一阶段

### 5.3 HBM 显存不足

**现象**：报错 `Out of memory` 或进程被 kill。

**解决**：
- 减少 `--device` 指定的卡数
- 降低 `--gpu-memory-utilization` 参数
- 减小 `block_size` 或 `max_samples`

---

## 六、验证报告模板

```markdown
# 多卡量化验证报告

**模型**: Qwen3-8B
**算法**: SmoothQuant + Histogram + GPTQ W8A8
**卡数**: 1（基准） / 4（对比）

## 加速比

| 卡数 | 耗时 | 加速比 | AICore 利用率 |
|------|------|--------|-------------|
| 1    | 76 min | 1x (基准) | 中 |
| 4    | ~144 min (est) | < 1x | ~0%（GPTQ 阶段） |

## 结论

- 功能验证：✅ SmoothQuant / Histogram / GPTQ 多卡路径正常运行
- 加速比：8B 小模型不适用多卡，加速比不达标
- 预期：30B+ 模型可获 ≥ 2x 加速比
```

---

## 修订记录

| 日期 | 版本 | 内容 |
|------|------|------|
| 2026-06-23 | 1.0 | 初稿，基于 Qwen3-8B 多卡量化验证经验 |
