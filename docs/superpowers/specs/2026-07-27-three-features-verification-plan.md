# 三特性分支规划与验证总计划

状态：规划稿（2026-07-27）  
说明：**详细验证报告**在各 case 执行完毕后补充（本文 §5 为报告模板，暂不填结果）。

## 1. 特性概览

| # | 特性 | 核心能力 | 目标分支 | 依赖 |
|---|------|----------|----------|------|
| 1 | Pipeline Generator | visit / forward 解耦；GeneratedRunner + RunGroup | `feat/pipeline-generator` | 无 |
| 2 | Pausable Forward | Adapter Bridge；简化 `generate_model_forward` | `feat/pausable-forward` | 1 |
| 3 | Hetero Calibration | 异构样本 cohort 调度 | `feat/hetero-calibration` | 1，推荐 2 |

设计细节：

- 特性 1：`docs/superpowers/specs/2026-07-27-pipeline-generator-design.md`
- 特性 2：`docs/superpowers/specs/2026-07-27-pausable-forward-feature-design.md`
- 特性 3：`docs/superpowers/specs/2026-07-27-hetero-calibration-design.md`
- PausableForward API：`docs/zh/contributing/design/pausable_forward.md`
- propagate 开关：`docs/superpowers/specs/2026-07-25-runner-propagate-design.md`

## 2. 分支策略

### 2.1 从当前混合分支拆分

当前 `feat/pausable-forward` 含 1+2+3 混合提交，合入前需 **拆分为独立 MR**：

1. **先** 从 master 切 `feat/pipeline-generator`，cherry-pick / 重组仅 Runner 与 propagate 相关提交。
2. **再** 基于合入后的 master 切 `feat/pausable-forward`，仅含 PausableForward + **一个 VLM** Adapter 迁移。
3. **最后** 切 `feat/hetero-calibration`，在 1、2 稳定基线上开发。

### 2.2 Omni 处理

- **已回退** Qwen2.5-Omni / Qwen3-Omni 原生 PausableForward 改造（commit `e8d4973` 中 Adapter 部分）。
- Omni 仅在特性 3 做 **最小 hetero**（纯图/纯视频/纯文本），**Qwen2.5-Omni 与 Qwen3-Omni 均固定 `transformers==4.57.3`**（msModelSlim 推荐版本，见 `config.ini`）。
- 禁止为 Qwen3-Omni 使用 transformers 5.x（MoE 键未适配）；禁止单条样本 image+video 并存。

### 2.3 当前工作区动作（2026-07-27）

- [x] 回退 Omni Adapter 与对应 UT 至 `e401d879` 前向实现
- [x] 删除 `omni-native-forward` 设计与计划文档
- [x] 删除 `omni_qwen3_smoke_w8a8.yaml`（依赖 5.x + 四模态，超出范围）
- [x] 阶段性验证：P1-VLM 双跑 MATCH、P3-Omni-min SUCCESS、P3-VL SUCCESS（见 `docs/superpowers/reports/2026-07-27-three-features-partial-verification.md`）
- [x] 按 §2.1 拆分分支：`feat/pipeline-generator` / `feat/pausable-forward` / `feat/hetero-calibration`
- [ ] 补跑 P1-LLM / P1-SD、P2-VL baseline 对照后完善完整验证报告

## 3. 环境约定（E2E）

```bash
source /usr/local/Ascend/cann-8.5.0/set_env.sh
source tools/quant-env.sh
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH}
export PYTHONPATH=/path/to/msmodelslim:$PYTHONPATH
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_DYNAMIC=FALSE
```

节点：`dev-123-ms`（NPU）；模型路径以节点 `/home/hongchuan/models/`、`/data/models/` 为准。

## 4. 验证 Case 矩阵

### 4.1 特性 1 — 重构无损（Adapter 不变，bit-exact）

| Case ID | 模态 | 模型 | YAML | Calib | 对比 |
|---------|------|------|------|-------|------|
| P1-LLM | LLM | Qwen3-8B 或 Qwen3.5-4B | equiv_dense_w8a8 | 文本 jsonl | baseline vs tip，双跑 SHA256 |
| P1-VLM | VLM | Qwen3-VL-4B | equiv_vl_w8a8 | calibImages | 同上 |
| P1-SD | SD | Wan2.2-TI2V-5B 等 | smoke w8a8 | 最小 calib | 同上 |

**通过标准**：所有 case MATCH；`propagate: true`；hetero 关闭。

### 4.2 特性 2 — Adapter Bridge 迁移无损（bit-exact）

| Case ID | 模型 | 变更范围 | YAML | Calib | 对比 |
|---------|------|----------|------|-------|------|
| P2-VL | Qwen3-VL-4B | 仅 `generate_model_forward` → Bridge | equiv_vl_w8a8 | calibImages | pre vs post migration SHA256 |

**通过标准**：MATCH；hetero 关闭；visit 路径未改。

### 4.3 特性 3 — 异构跑通（无报错，非 bit-exact）

| Case ID | 模型 | Adapter 变更 | YAML | Calib | 通过标准 |
|---------|------|--------------|------|-------|----------|
| P3-VL | Qwen3-VL-4B | opt-in + 可选 `handle_dataset` | equiv_vl_hetero_w8a8 | calibHeteroVL | SUCCESS，cohort 日志正常 |
| P3-Omni-min | Qwen2.5-Omni-7B 或 Qwen3-Omni L6 | 无 forward 改动；**tf 4.57.3（推荐）** | hetero w8a8 yaml | 纯图/纯视频/纯文本各 1 | SUCCESS，无 shape error |

**禁止**：Omni 单样本 image+video 并存；Qwen3-Omni 使用非推荐 transformers 版本（如 5.x）。

## 5. 验证报告模板（执行后填写）

> 路径建议：`docs/superpowers/reports/2026-07-XX-feature-N-verification.md`

```markdown
# 特性 N 验证报告

**日期**:
**执行人**:
**分支 / commit**:

## 修改摘要
（本特性涉及文件列表）

## Case 结果

| Case ID | 模型 | 结果 | 耗时 | 日志 |
|---------|------|------|------|------|
| | | ✅/❌ | | |

## SHA256 对照（特性 1/2）
| 文件 | baseline | tip | 一致 |
|------|----------|-----|------|

## 异构日志摘录（特性 3）
（cohort / park / phase_order 关键行）

## 遗留问题
```

## 6. 已知风险

| 风险 | 影响 | 缓解 |
|------|------|------|
| Qwen3-Omni + 非推荐 transformers（如 5.x） | MoE 键 load 失败 | **固定 `transformers==4.57.3`**（config.ini） |
| image+video 同条 Omni 样本 | 4.57.x RuntimeError | hetero 集拆分纯模态 |
| 版本预检仅 semver | 不拦运行时 bug | 文档矩阵 + case 固定 tf 版本 |
| 混合分支难 review | MR 过大 | 按 §2.1 拆三分支 |
