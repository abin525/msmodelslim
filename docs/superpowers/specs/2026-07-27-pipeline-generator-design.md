# 特性 1：Pipeline Generator + Runner 调度重构（Run / RunGroup）

状态：设计稿（2026-07-28 修订）  
目标分支：`feat/pipeline-generator`（自 `master` 切出）  
依赖：**无**

## 1. 定位

本特性是 **Runner 视角** 的大型调度重构：

1. visit / forward 两条 pipeline 解耦；
2. 引入 `Run` / `RunGroup`，多样本严格 barrier 调度；
3. 可选 `spec.runner.propagate`。

**Runner 只消费 `Generator[ProcessRequest, …]`**，不关心 generator 由手写逻辑还是 PausableForward Bridge 产生。

## 2. 与特性 2 / 3 的关系

```text
master
  ├── feat/pipeline-generator   (本特性：Runner 调度)
  │         └── feat/hetero-calibration   (特性3：在 Run/RunGroup 上追加异构)
  │
  └── feat/pausable-forward     (特性2：独立；只改 Adapter，不改 Runner)
```

| 特性 | 依赖 | 改动面 |
|------|------|--------|
| 1 Pipeline Generator | 无 | Runner / Run / RunGroup / propagate |
| 2 Pausable Forward | **无（与 1 并行）** | `pausable_forward` + Bridge + **Adapter** |
| 3 Hetero Calibration | **仅依赖 1** | Run/RunGroup cohort/park + Adapter opt-in |

## 3. 目标

1. `generate_model_visit` / `generate_model_forward` 按 Processor 是否 data-free 选型。
2. `GeneratedRunner` + `Run` / `RunGroup`：多样本同 target barrier。
3. Adapter **不变** 时，相对改造前 **bit-exact**。

## 4. 非目标

- **不**引入 / 不迁移 PausableForward、Bridge（特性 2）。
- **不**实现异构 cohort（特性 3）。
- **不**改任何模型 Adapter 的 `generate_model_forward`。

## 5. 应包含 / 不应包含

**应包含：** `run_protocol.py`、`run.py`、`run_group.py`、`generated_runner.py`、`pipeline_interface`、propagate、Runner UT。

**不应包含：** `pausable_forward.py`、`generated_run.py`、Adapter Bridge 迁移、hetero。

### 5.1 解耦点

样本身份标签放在 Runner 侧（如 `run_protocol` identity context），禁止 `from pausable_forward import …`。  
`Run` 优先 `send_decision`（若有），否则 `send`（兼容手写 generator）。

## 6. 验证

P1-LLM / P1-VLM / P1-SD：Adapter 不变；SHA256 bit-exact；`propagate: true`；hetero 关闭。
