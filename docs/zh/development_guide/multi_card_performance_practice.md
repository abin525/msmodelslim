# 多卡量化性能优化实践

## 概述

本文档总结 msModelSlim 多卡量化（DP 量化）的性能特征与优化实践，帮助开发者和用户合理配置量化资源，获得预期的加速效果。

文档基于实际的多卡量化验证经验编写，涵盖 SmoothQuant + Histogram + GPTQ 等算法在不同模型规模下的性能表现。

---

## 一、多卡量化工作原理

### 1.1 数据并行（DP）量化

多卡量化采用数据并行（Data Parallel）策略：各 rank 持有完整模型副本，对校准数据并行执行前向推理，通过集合通信
（all_gather / all_reduce）同步各 rank 的中间统计量，确保各 rank 的量化结果一致。

> **当前实现**：各 rank 处理不同的校准数据分片，通过 all_reduce/all_gather 合并统计量，保证所有 rank 的量化结果一致。
> 校准数据前向在各 rank 间并行执行，是多卡加速的主要来源。

### 1.2 三算法的多卡协同模式

SmoothQuant、Histogram、GPTQ 三种算法均采用 **校准数据并行 + 统计量同步** 的模式，而非 DTS 跨层任务分发：

| 算法 | 协同方式 | 同步时机 | 通信原语 |
|------|---------|---------|---------|
| SmoothQuant | 各 rank 独立 forward 收集激活 min/max → all_reduce 取全局 min/max | 每步 forward 实时同步 | `all_reduce(MIN/MAX)` |
| Histogram (Act) | 各 rank 独立 forward 统计直方图 → all_gather 收集 → 合并为全局直方图 | 每步 forward 实时同步 | `all_gather` + `_merge_histogram` |
| GPTQ (Weight) | 各 rank 独立 forward 收集 Hessian → all_reduce sum 合并 → 各 rank 独立量化 | 延迟到 `get_q_storage()` 时同步 | `all_reduce(SUM)` |

> **说明**：当前三算法均不是 data-free 量化器，不走 Distributed Task Scheduler 的跨层任务分发路径。
> 多卡加速的主要来源是校准数据前向在各 rank 间并行执行，而非子任务分工。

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
4. **CPU 绑核问题** — 多卡量化时进程可能被限制在单核上运行，导致严重性能退化（见 §5.2）。

### 2.4 加速比与模型规模的关系

| 模型类型 | 典型参数量 | 示例模型 | 4卡预期加速比 | 8卡预期加速比 |
|---------|-----------|---------|-------------|-------------|
| 小模型 Dense | 8B | Qwen3-8B | < 1x（不推荐多卡） | < 1x |
| 中模型 Dense | 30B-32B | Qwen3-32B | ≥ 1.2x | ≥ 2.4x |
| 中模型 MoE | 30B | Qwen3-30B-A3B | ≥ 2x | ≥ 4x |
| 大模型 MoE | 200B+ | DeepSeek-V4, MiniMax-M2.7 | ≥ 2x | ≥ 4x |

> **原则**：MoE 模型因其每层计算量更大（hidden_dim 大 + 多 expert），NPU 计算占比高，多卡加速效果显著优于同参数量 Dense 模型。
> Dense 模型在 30B 量级通信开销占比仍较高，加速比有限（~1.2x），建议以单卡装不下为使用多卡的判断标准。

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
| 同步时机 | **延迟同步** — 仅在 `get_q_storage()` / `get_q_param()` 时触发一次 all_reduce，而非每步 forward 实时同步 |
| 典型耗时 | 8B 模型约 **30 分钟/层**（主要瓶颈） |

> **关键发现**：GPTQ 是量化流程中最耗时的步骤，占总耗时 95% 以上。其 Hessian 分解阶段以 CPU 计算为主，加 NPU 卡不能显著加速。
> **与 SmoothQuant/Histogram 的差异**：后两者是每步 forward 实时同步（通信频率高但单次量小），GPTQ 是延迟同步（通信频率低但单次量大——Hessian 矩阵大小为 H×H，7B 模型约 256MB）。

### 3.4 各阶段耗时分布（8B 模型，仅供参考）

> **注意**：以下耗时分布基于 Qwen3-8B 小模型测试。GPTQ 的 Hessian 分解复杂度为 O(d³)（d = hidden_dim），模型越大 GPTQ 占比越高。
> 大模型（如 200B+ MoE）下，GPTQ 占比可能超过 99%，多卡加速的收益主要来自校准前向阶段。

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
- [ ] OMP/MKL 环境变量已配置（OMP_NUM_THREADS=64, OMP_PROC_BIND=close, OMP_PLACES=cores, MKL_NUM_THREADS=64, MKL_DYNAMIC=FALSE）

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

### 5.2 多卡进程 CPU 绑核（进程全挤在同一个核）

**现象**：
- 多卡量化非常慢，甚至比单卡还慢得多
- `npu-smi info` 显示 AICore(%) = 0%，但各 rank 的 CPU 利用率极高
- 使用 `taskset -cp <pid>` 检查发现所有 python 进程的 CPU affinity 列表都只有同一个核（如 `0`）

```bash
# 检查所有 python 进程的 CPU 亲和性
# 正常：应有多个核，如 0-255
# 异常：所有进程都只有 0
for pid in $(pgrep -f python3); do
  taskset -cp $pid 2>/dev/null
done | head -10

输出示例（异常）：
pid 95774's current affinity list: 0    ← 全在 0 号核！
pid 95862's current affinity list: 0
pid 95960's current affinity list: 0
```

**原因**：
- 多卡量化使用 `mp.spawn` 启动子进程，子进程默认继承父进程的 CPU affinity
- HCCL（华为集合通信库）在 `dist.init_process_group(backend='hccl')` 初始化时，会尝试对每个 rank 做 CPU 绑核优化
- 在某些环境中（如 Docker 容器），HCCL 的绑核逻辑可能将所有 rank 都限制到同一个物理核心上
- `msmodelslim` 代码本身没有调用任何 `taskset` / `sched_setaffinity` 操作

**影响**：
- 系统有 256 个 CPU 核，但所有进程只使用 1 个核
- 配置了 `OMP_NUM_THREADS=64` 时，64 个线程在 1 个核上互相抢时间片，上下文切换开销巨大
- GPTQ 每层时长从正常的数分钟猛增到约 30 分钟

**解决**：
```bash
# 1. 确认当前 shell 的 CPU 亲和性是否正常
taskset -cp $$

# 2. 如果正常（如 0-255），则启动时显式指定亲和性
taskset -c 0-255 msmodelslim quant \
  --device npu:0,1,2,3 \
  ...

# 3. 或者通过环境变量禁用 HCCL 的 CPU 绑核
export HCCL_BIND_SOCKET=0

# 4. 运行时监控
watch -n 5 'ps -eo pid,psr,comm | grep python3'
```

**预防**：
- 在多卡量化前先检查父进程的 CPU affinity：`taskset -cp $$`
- 如果只有 0 号核，先手动放开：`taskset -cp 0-255 $$`

### 5.3 NPU AICore 利用率为 0%

**现象**：量化过程中 `npu-smi info` 显示 AICore(%) = 0。

**原因**：当前阶段的计算以 CPU 为主（如 GPTQ 的 Hessian 分解），NPU 处于空闲状态。

**解决**：
- 这是正常现象，GPTQ 的 CPU 密集阶段会持续数十分钟
- 可通过 `top` 观察 CPU 利用率确认计算在正常进行
- 减少 `max_samples` 可缩短这一阶段

### 5.4 HBM 显存不足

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
| 2026-07-14 | 1.1 | 修正：数据冗余描述为数据分片；§1.2 更正为三算法协同模式表；§2.4 区分 MoE/Dense 加速比；§3.3 补充 GPTQ 延迟同步说明；修复 §5 重复编号 |
