# 三特性分支规划与验证总计划

状态：规划稿（2026-07-28 修订）

## 1. 概览

| # | 特性 | 目标分支 | 依赖 |
|---|------|----------|------|
| 1 | Pipeline Generator + Run/RunGroup | `feat/pipeline-generator` | 无 |
| 2 | Pausable Forward（Adapter Bridge） | `feat/pausable-forward` | **无（∥1）** |
| 3 | Hetero Calibration | `feat/hetero-calibration` | **仅 1** |

```text
master
  ├── feat/pipeline-generator
  │         └── feat/hetero-calibration
  └── feat/pausable-forward
```

## 2. 拆分原则

1. **特性 1**：Runner 调度重构；无 Bridge、无 Adapter 迁移、无 hetero。
2. **特性 2**：自 master 独立；只改 Adapter + PausableForward；不改 Runner。
3. **特性 3**：基于特性 1；追加异构；不依赖特性 2。

## 3. 验证

- P1：Adapter 不变，bit-exact
- P2：VL Bridge 迁移，bit-exact
- P3：hetero 跑通（VL + Omni 纯模态）

## 4. 勾选

- [x] 依赖关系修订（1∥2，3⊂1）
- [x] 按正确依赖重建三分支（1∥2，3⊂1）
- [ ] 完整验证报告
