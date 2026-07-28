# 特性 3：异构校准（Heterogeneous Calibration）

状态：设计稿（2026-07-28 修订）  
目标分支：`feat/hetero-calibration`（基于 **已合入的特性 1**）  
依赖：**仅特性 1**

## 1. 定位

在特性 1 的 Run/RunGroup 上追加异构 cohort/park。**不依赖特性 2。**

## 2. 关系

```text
feat/pipeline-generator
        └── feat/hetero-calibration
feat/pausable-forward   ← 正交
```

## 3. 目标

1. `HeterogeneousScheduleOptionalInterface`
2. cohort + park + phase_order
3. VL 主验（不改 forward）；Omni 最小验（纯模态，tf 4.57.3）

## 4. 非目标

不要求 bit-exact；不要求 Omni Bridge；不解决 5.x MoE 键。

## 5. 范围

**含：** 异构接口、Run/RunGroup/GeneratedRunner cohort 逻辑、VL opt-in、Omni 手写 forward hetero。

**不含：** 新引入 PausableForward/Bridge。
