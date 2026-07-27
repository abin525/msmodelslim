# 特性 2：Pausable Forward（Adapter Bridge）

状态：设计稿（2026-07-27）  
目标分支：`feat/pausable-forward`（基于 **已合入 master 的特性 1**）  
依赖：特性 1（Pipeline Generator / GeneratedRunner / RunGroup）

> 实现细节与 API 说明见 `docs/zh/contributing/design/pausable_forward.md`。  
> 本文档定义 **特性边界、分支范围、验证口径**，与特性 1 文档互补。

## 1. 背景与目标

### 1.1 问题

Adapter 手写 `generate_model_forward` generator 时，容易漏掉 rotary、mask、多模态 fusion、deepstack 等 **块间真实逻辑**，维护成本高且易与上游 transformers 漂移。

### 1.2 目标

1. 提供 **PausableForward** 内核：在 native `forward` 路径上用 pre-hook 暂停，主线程校准后 Continue / ReplaceOutput。
2. 提供 **Adapter Bridge** 契约：`ForwardInvocation` + `TargetPlan` → `generated_forward_from(...)`，Adapter 不再手写逐层拆 hidden。
3. **等价性**：选定 **一个 VLM** Adapter 迁移至 Bridge 后，相对迁移前同配置量化结果 **bit-exact**。

### 1.3 非目标

- 不强制所有模型一次性迁移（按模型逐步推进）。
- **不在 Omni 上验证 Bridge 迁移**：Qwen3-Omni MoE 在 transformers 5.x 存在 `gate_up_proj` 融合键与 checkpoint 逐 expert 键不一致、image+video 联合路径 bug 等问题，缺系统性权重映射与版本矩阵，**回退 Omni 原生 forward 改造**。
- checkpoint resume 属 `feat/generated-runner-schedule`，不在本特性范围。

## 2. 核心设计

### 2.1 组件

| 组件 | 文件 | 职责 |
|------|------|------|
| PausableForward | `pausable_forward.py` | hook、worker 线程、ReplaceOutput 对齐 |
| Adapter Bridge | `generated_run.py` | `ForwardInvocation`、`TargetPlan`、`generated_forward_from` |
| Run 消费 | `run.py` | `send_decision(Continue \| ReplaceOutput \| Cancel)` |
| 懒加载 | Adapter `on_pause` | meta placeholder + 原地 materialize（Qwen3-VL 模式） |

### 2.2 Adapter 迁移清单

1. `generate_model_visit` **保持不变**（特性 1 路径）。
2. `generate_model_forward` 改为返回 `generated_forward_from(ForwardInvocation.from_inputs(...), TargetPlan(...))`。
3. 选择稳定 `pause_at`（类名 glob 或模块路径）。
4. 需要 layer-wise 懒加载时：启动前填满 `ModuleList` 占位，`on_pause` 内 materialize。

### 2.3 推荐首个迁移模型

**Qwen3-VL**（已在特性分支上具备 `HeterogeneousScheduleOptionalInterface` opt-in 声明，但 **特性 2 验证时不开启 hetero**）：

```python
TargetPlan(
    stage="process",
    pause_at=["visual", Qwen3VLTextDecoderLayer],
    name_prefix="model",
    on_pause=materialize_decoder_layer,
)
```

## 3. 分支范围

**应包含：**

- `pausable_forward.py`、`generated_run.py` 及 Bridge 相关 UT；
- **一个** VLM Adapter 的 forward 迁移（建议 Qwen3-VL）；
- `lab_practice/pausable_forward_vlm_minimal.py` 等示例。

**不应包含（或已回退）：**

- Qwen2.5-Omni / Qwen3-Omni `generate_model_forward` 原生 forward 改造；
- 异构 cohort 调度逻辑（特性 3）；
- transformers 5.x MoE 权重键 remap。

## 4. 验证计划（合入前）

详见总计划 `docs/superpowers/specs/2026-07-27-three-features-verification-plan.md` §4.2。

### 4.1 验收目标：Adapter 迁移无损性

| 维度 | 要求 |
|------|------|
| 对比基准 | **同一 VLM**、迁移前 Adapter（手写 forward generator） |
| 通过标准 | SHA256 bit-exact |
| 配置 | 同 yaml、同 calib、同 NPU；`propagate: true`；hetero **关闭** |

### 4.2 建议 Case

| 项 | 值 |
|----|-----|
| 模型 | Qwen3-VL-4B-Instruct（或 8B 减层） |
| YAML | `lab_practice/equiv/equiv_vl_w8a8.yaml` |
| Calib | calibImages（单模态图即可，与特性 3 区分） |
| 对比 | pre-migration commit vs post-migration commit，各双跑 |

### 4.3 可选扩展（非合入阻塞）

- Qwen3 dense LLM 仅 Bridge 单元测试，不做全量 E2E SHA256；
- SD 模型暂不迁移 Adapter。

## 5. Omni 说明

Omni 保留 **改造前** 手写 forward + `dual_forward` visual 合并逻辑（`transformers==4.57.3` 矩阵下已验证 hetero 冒烟）。  
不在本特性做 Bridge 迁移；transformers 升级至 5.x 需另立「MoE 权重融合/拆分映射」能力，不在当前三条特性范围内。

## 6. 与特性 1 / 3 的关系

- **依赖特性 1**：Bridge 只替换 `generate_model_forward` 的 generator 实现，Runner 选型逻辑不变。
- **特性 3 依赖本特性**：异构 forward 路径假定 Bridge/native forward 语义正确；特性 3 在 1、2 合入后再开分支开发。
