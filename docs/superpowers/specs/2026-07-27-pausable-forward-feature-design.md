# 特性 2：Pausable Forward（Adapter Bridge）

状态：设计稿（2026-07-28 修订）  
目标分支：`feat/pausable-forward`（自 `master` 切出，**与特性 1 并行独立**）  
依赖：**无**

## 1. 定位

面向 **模型适配器**：native `forward` + hook 暂停 → 兼容的 `ProcessRequest` generator。

**不修改 Runner。** Runner 仍只看到 generator。特性 1 是否合入不影响本特性。

## 2. 关系

```text
master
  ├── feat/pipeline-generator → feat/hetero-calibration
  └── feat/pausable-forward     ← 本特性（独立）
```

- 不基于特性 1。
- 不改 `GeneratedRunner` / `Run` / `RunGroup`。
- 特性 3 不依赖本特性。

## 3. 目标

1. PausableForward 内核。
2. Bridge：`ForwardInvocation` + `TargetPlan` → `generated_forward_from`。
3. 一个 VLM（Qwen3-VL）迁移后 bit-exact。

## 4. 非目标

不改 Runner；不做 hetero；不迁移 Omni。

## 5. 范围

**含：** `pausable_forward.py`、`generated_run.py`、决策类型（与特性 1 的 `run_protocol` 决策子集同构）、VL/可选 Qwen3 Adapter 迁移、UT。

**不含：** Run/RunGroup/GeneratedRunner 调度、propagate、hetero。

## 6. 验证

P2-VL：仅改 Adapter；vs 迁移前 SHA256 bit-exact。
