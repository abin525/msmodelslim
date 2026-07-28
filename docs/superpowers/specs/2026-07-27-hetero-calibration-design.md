# 特性 3：异构校准（Heterogeneous Calibration）

状态：设计稿（2026-07-27）  
目标分支：`feat/hetero-calibration`（基于 **特性 1 + 2 均已合入 master**）  
依赖：特性 1（RunGroup / 多 lane barrier）、特性 2（推荐：VLM 已走 PausableForward，forward 语义可信）

## 1. 背景与目标

### 1.1 问题

多模态校准集中，不同样本可能激活不同子模块（仅图、仅文、图+文等）。默认 RunGroup 要求所有 lane 在同一 barrier 到达相同 `TargetId`，否则报错退出。

### 1.2 目标

1. Adapter 可选实现 `HeterogeneousScheduleOptionalInterface`：
   - `allow_heterogeneous_schedule() -> bool`
   - `get_target_phase_order() -> Sequence[str]`（fnmatch 粗粒度 phase）
2. RunGroup 将「下一 target 相同」的 lane 划为 cohort，按 phase_order 依次推进；暂不需要的 lane **park**。
3. **VL 主验证**：Adapter forward **不改动**（沿用特性 2 迁移结果或特性 1 下原有 forward）；仅允许改 `handle_dataset` 以放行异构样本。
4. **Omni 最小验证**：仅 **纯图 + 纯视频 + 纯文本** 三模态各一条（无 image+video 同屏）；**随模型切换 transformers 版本**（见 §5）。

### 1.3 非目标

- 不要求 Omni 走 PausableForward Bridge。
- 不要求异构路径与同质路径 bit-exact（验收为 **无报错跑通** + 权重可保存）。
- 不解决 transformers 5.x Qwen3-Omni MoE 权重加载 / image+video joint bug（需独立能力）。

## 2. 核心设计

### 2.1 接口

```python
class HeterogeneousScheduleOptionalInterface(ABC):
    def allow_heterogeneous_schedule(self) -> bool: ...
    def get_target_phase_order(self) -> Sequence[str]: ...
```

`GeneratedRunner` 在创建 RunGroup 时读取 Adapter opt-in；为 `True` 时启用 cohort 调度。

### 2.2 Phase Order 示例

| 模型 | `get_target_phase_order()` |
|------|----------------------------|
| Qwen3-VL | `("model.visual", "model.language_model.layers.*")` |
| Qwen2.5-Omni | `("audio_tower", "visual", "model.layers.*")` |

路径与 `TargetPlan.name_prefix`、`ProcessRequest.name` 一致。

### 2.3 与 visit / forward 的关系

- **Visit pipeline**（data-free）：通常不涉及异构（无 per-sample forward 差异）。
- **Forward pipeline**（校准）：异构主场景；park 的 lane 不参与当前 cohort 的 processor，resume 时对齐下一共享 target。

### 2.4 `handle_dataset` 调整

若现有 Adapter 过滤掉「非全模态」样本，验证特性 3 时可 **仅修改 dataset 处理**：

- 保留多条异构样本（如 calibHetero：纯图 / 纯文 / 图+文）；
- 不修改 `generate_model_forward` 主体逻辑。

## 3. 分支范围

**应包含：**

- `optional_interface.py` 中异构接口（若特性 1 已合入则仅扩展 RunGroup cohort 逻辑）；
- `generated_runner.py` / `run.py` 中 cohort、park、phase_order 调度；
- VL Adapter：`allow_heterogeneous_schedule` + `get_target_phase_order`（Qwen3-VL）；
- lab yaml：`calibHetero` / `calibHeteroVL` 等。

**Omni（最小）：**

- 保留手写 forward + `dual_forward` visual 合并；
- 校准集：**禁止** 单条样本同时含 image+video（避开 4.57.x joint bug）；
- 样本组成：纯图、纯视频、纯文本各 1 条。

**不应包含：**

- Omni Bridge / 原生 PausableForward 迁移；
- transformers 5.x MoE state_dict remap。

## 4. 验证计划（合入前）

详见 `docs/superpowers/specs/2026-07-27-three-features-verification-plan.md` §4.3。

### 4.1 验收目标：异构跑通（非 bit-exact）

| 维度 | 要求 |
|------|------|
| VL 主 case | 量化 **SUCCESS**，日志可见 cohort / park，无 hang、无 barrier 报错 |
| Adapter | forward 实现 **不变**（仅 dataset / opt-in 接口） |
| 输出 | 权重分片正常落盘 |

### 4.2 VL 建议 Case

| 项 | 值 |
|----|-----|
| 模型 | Qwen3-VL-4B-Instruct |
| YAML | `lab_practice/equiv/equiv_vl_hetero_w8a8.yaml`（或同等） |
| Calib | calibHeteroVL：纯图 / 纯文 / 图文混合 |
| transformers | 与 config.ini 声明一致（如 4.57.1） |

### 4.3 Omni 最小 Case（可选，非 VL 阻塞）

| 项 | 值 |
|----|-----|
| 模型 | Qwen2.5-Omni-7B |
| transformers | **4.57.3**（config.ini） |
| Calib | 3 条：**纯图**、**纯视频**、**纯文本**（分三条样本，勿混 image+video） |
| 验收 | SUCCESS，无 shape mismatch |

## 5. Transformers 版本（Omni）

**Qwen3-Omni 与 Qwen2.5-Omni 均使用 msModelSlim 推荐版本**（`config.ini` → `[ModelAdapterDependencies]`）：

| 模型 | 推荐 transformers | 安装 |
|------|-------------------|------|
| Qwen2.5-Omni-7B | `==4.57.3` | `pip install transformers==4.57.3` |
| Qwen3-Omni-30B-A3B-* | `==4.57.3` | `pip install transformers==4.57.3` |

说明：

- 版本预检读取 `config.ini` 中 `qwen3_omni_moe = {"transformers": "==4.57.3"}`；**请勿**为 Qwen3-Omni 单独升级至 5.x（MoE 融合键与 layer-wise 加载路径尚未适配）。
- 校准时避免 **单条样本 image+video 并存**（4.57.x deepstack joint 已知问题）；异构验证用 **纯图 / 纯视频 / 纯文本** 分条样本即可。
- 若未来官方要求 ≥5.2.0 且需四模态同条 calib，须先合入 MoE 权重键映射能力后再更新推荐版本。

## 6. 开发顺序

```text
feat/pipeline-generator  ──merge──► master
         │
feat/pausable-forward    ──merge──► master
         │
feat/hetero-calibration  ──开发──► merge
```

特性 3 **不**与特性 1/2 同分支并行开发，避免 Runner / Adapter 变因混杂。
