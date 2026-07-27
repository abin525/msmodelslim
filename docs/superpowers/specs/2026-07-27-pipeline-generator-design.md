# 特性 1：Pipeline Generator（visit / forward 解耦）

状态：设计稿（2026-07-27）  
目标分支：`feat/pipeline-generator`（自 `master` 切出，**不含** PausableForward 迁移与异构调度）  
依赖：无（本特性为 Runner 层基础重构）

## 1. 背景与目标

### 1.1 问题

旧 Runner 将「遍历模块改权重」与「带校准数据的 forward」混在同一调度路径中，Adapter 被迫在一种 generator 里同时表达 visit 与 forward 语义，Processor 是否 data-free 的区分也不清晰。

### 1.2 目标

1. **解耦两条 pipeline**：
   - `generate_model_visit`：仅当 pipeline 内 **全部** Processor 为 data-free 时使用；
   - `generate_model_forward`：当 **任一** Processor 需要校准数据时使用。
2. **统一调度入口**：`GeneratedRunner` 通过 `init_pipeline_generators` 按 Processor 类型自动选型，Adapter **无需**感知 Runner 内部实现。
3. **等价性**：在 Adapter **不变**、YAML **不变**（除可选 `spec.runner.propagate`）前提下，量化输出权重与改造前 **bit-exact**。

### 1.3 非目标

- 不要求 Adapter 改用 PausableForward / `ForwardInvocation`（属特性 2）。
- 不要求支持异构样本 barrier（属特性 3）。
- 不改造 Omni 适配器（MoE 权重键名、transformers 5.x 融合拆分等问题暂缺系统性支持）。

## 2. 核心设计

### 2.1 接口契约（`PipelineInterface`）

| 方法 | 触发条件 | 语义 |
|------|----------|------|
| `generate_model_visit(model)` | 全部 Processor `is_data_free()` | 按模块 visit，无校准输入 |
| `generate_model_forward(model, inputs)` | 任一 Processor 非 data-free | 按 forward 路径 yield `ProcessRequest`，多样本各一条 generator |

选型逻辑（`GeneratedRunner`）：

```python
use_forward_pipeline = any(not unit.processor.is_data_free() for unit in process_units)
```

### 2.2 多样本与 RunGroup

- forward 路径：每个校准样本对应 **独立** compatible generator；
- `RunGroup` 在默认模式下要求各 lane 在 barrier 处到达 **相同** `TargetId`；
- 样本 pipeline 不一致且未开启异构时，RunGroup 报错并提示（为特性 3 预留扩展点，本特性默认 **关闭** 异构）。

### 2.3 误差传播开关（`spec.runner.propagate`）

详见 `docs/superpowers/specs/2026-07-25-runner-propagate-design.md`。

- 默认 `propagate: true`，与现网 ReplaceOutput 行为一致；
- 等价性验证须在 `propagate: true`、**hetero 关闭** 下进行。

### 2.4 关键源码

| 模块 | 职责 |
|------|------|
| `pipeline_interface.py` | visit / forward 双接口定义 |
| `generated_runner.py` | `init_pipeline_generators`、`advance_pipeline_generators`、RunGroup 调度 |
| `run.py` / `run_protocol.py` | lane 状态、barrier、Continue / ReplaceOutput |
| `layer_wise_runner.py` | 薄封装，委托 GeneratedRunner |

## 3. 分支范围

**应包含：**

- Runner / RunGroup 重构与 `propagate` YAML 支持；
- 与上述相关的 UT；
- 等价性 lab yaml（`lab_practice/equiv/`）。

**不应包含：**

- `pausable_forward.py`、Adapter Bridge（特性 2）；
- `HeterogeneousScheduleOptionalInterface` 实现与 Omni/VL 异构 opt-in（特性 3）；
- 任何 Omni `generate_model_forward` 原生 forward 迁移。

## 4. 验证计划（合入前）

验证报告模板见 `docs/superpowers/specs/2026-07-27-three-features-verification-plan.md` §4.1。  
**合入前只完成执行与记录；详细报告在全部 case 跑完后统一补充。**

### 4.1 验收目标：重构无损性（Adapter 不变）

| 维度 | 要求 |
|------|------|
| 对比基准 | 改造前同分支基点（或 tagged baseline）同 YAML、同模型、同 calib |
| 通过标准 | 输出 `quant_model_weights*.safetensors` 逐文件 SHA256 **完全一致** |
| 配置 | `propagate: true`；异构 **关闭**；双跑（run1/run2）自洽 |

### 4.2 建议 Case（各选 1，可增减）

| 模态 | 模型示例 | YAML / calib | 说明 |
|------|----------|--------------|------|
| LLM | Qwen3-8B 或 Qwen3.5-4B | 现有 w8a8 最小 yaml | 纯文本 calib |
| VLM | Qwen3-VL-4B-Instruct | `equiv_vl_w8a8.yaml` + calibImages | **不**改 Adapter forward 实现 |
| SD | Wan2.2-TI2V-5B 或 HunyuanVideo | 现有 smoke yaml | 验证非 LLM 路径 |

### 4.3 Case 记录字段（执行时填写）

- 模型路径、层数（是否减层）、NPU 设备、commit SHA；
- baseline / tip 各跑耗时、权重分片数与 SHA256 表；
- 结论：MATCH / DIFF + 日志路径。

## 5. 与特性 2 / 3 的关系

```text
特性 1 (pipeline generator)
    │
    ├──► 特性 2 (pausable forward) — 仅替换 forward generator 实现方式，visit 不变
    │
    └──► 特性 3 (hetero calibration) — 在特性 1 的 RunGroup 上扩展 cohort 调度；依赖 1，推荐在 2 合入后再开发
```

特性 1 **必须先合入** `master`，作为 2、3 的共同基线。
