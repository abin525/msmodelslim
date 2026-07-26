# Runner `propagate` 开关与调度等价性验证

状态：已批准（2026-07-25）  
分支：`feat/pausable-forward`  
相关：`docs/zh/design/pausable_forward.md`、异构调度（`HeterogeneousScheduleOptionalInterface`）

## 1. 目标

1. **配置开关**：控制 processor 产出的 `outputs` 是否经 `ReplaceOutput` 回写到 Run/RunGroup（误差传播）。
2. **等价性验证**：在默认配置下证明 GeneratedRunner / RunGroup 调度重构相对旧行为是等价的（同输入同权重）。

非目标：改动异构调度语义；改动 PausableForward hook 机制；改变 processor 内部校准逻辑。

## 2. 配置设计（方案 A）

### 2.1 YAML 形态

`spec.runner` 支持 **字符串（旧）** 或 **对象（新）**：

```yaml
spec:
  runner: layer_wise          # 兼容：仅类型

  runner:
    type: layer_wise          # RunnerType；缺省沿用各 apiversion 原默认
    propagate: true           # bool，默认 true
```

字段：

| 字段 | 类型 | 默认 | 含义 |
|------|------|------|------|
| `type` | `RunnerType` | 与现网各 service 一致（如 `auto` / `layer_wise`） | 选择 Runner 实现 |
| `propagate` | `bool` | `true` | 是否用 processor `outputs` 做 `ReplaceOutput` |

### 2.2 语义

当前 `_run_target`：

- `outputs is None` → `Continue`
- 否则 → `ReplaceOutput(per-lane outputs)`

引入开关后：

| `propagate` | 行为 |
|-------------|------|
| `true`（默认） | 保持现网：有 `outputs` 则 `ReplaceOutput`，否则 `Continue` |
| `false` | **始终** `Continue`；processor 仍执行（可校准/改权重），但不把 `outputs` 注入下游 |

说明：`propagate: false` 不跳过 processor 的 `process()`，只关闭「回写决策」。

### 2.3 配置模型

在 `modelslim_v1`（及复用该 spec 的 multimodal VLM/SD）中：

```text
RunnerConfig
  type: RunnerType
  propagate: bool = True

# ModelslimV1ServiceConfig.runner: Union[RunnerType, RunnerConfig]
# 校验/归一化后对外统一为 RunnerConfig（或提供 .type / .propagate 访问器）
```

兼容策略：

- 输入为 `str` / `RunnerType` → 归一成 `RunnerConfig(type=..., propagate=True)`
- 输入为 `dict` / `RunnerConfig` → `model_validate`
- 既有仅写 `runner: layer_wise` 的 YAML **无需修改**

读取处：所有 `_choose_runner_type` / `_create_runner` 改为使用 `runner.type`（或归一化后的对象）。

### 2.4 运行时接线

1. QuantService 创建 Runner 时传入 `propagate=spec.runner.propagate`（归一化后）。
2. `GeneratedRunner`（及经其调度的 `LayerWiseRunner` / `DPLayerWiseRunner`）在 `_run_target` 中：

```text
if not self.propagate or outputs is None:
    return Continue()
return ReplaceOutput(...)
```

3. `PPRunner`（model_wise）：若走同一 `_run_target` 则一并生效；否则在其等价决策点复用同一语义（实现时核对，避免漏接）。

日志（INFO，一次即可）：`Runner propagate=%s`。

## 3. 等价性验证矩阵

前置：**hetero 关闭**（默认；Omni 若 adapter 默认开 hetero，验证时需临时关或换非 Omni 模型）、**`propagate: true`**。

| # | 模型 | 目的 | 环境备注 |
|---|------|------|----------|
| 1 | Qwen3-0.6B | 快速冒烟 | dev-123 有权重 |
| 2 | Qwen3-14B | dense 主线 | lab yaml 已有 |
| 3 | Qwen2.5-Omni-7B | 多模态 visit/forward | 已有 E2E 环境 |
| 4 | Qwen2.5-VL-7B（可选） | VLM | 有权重再跑 |

方法：

- 对照组：重构前基线 commit（或合入前 `master` 同配置产物）vs 当前分支。
- 同 `config_path`、同校准集、同 `device`、同随机种子（service 内已 `seed_all(42)`）。
- 判据：`quant_model_description.json` 与各 `*.safetensors` **逐 tensor 数值一致**（优先 bit-exact；若 NPU 非确定再约定 atol/rtol 并记录）。

`propagate: false` 单独做 **行为差异** 冒烟（不要求与基线权重一致）：确认决策为 `Continue`，且任务能跑通。

## 4. 测试

- 配置：字符串 / 对象 / 默认 `propagate` / 显式 `false` 的 pydantic 用例。
- Runner：mock processor 写 `outputs` 时，`propagate=True` → `ReplaceOutput`；`False` → `Continue`。
- 回归：现有 `test_generated_runner` / quant_config 用例更新对 `runner` 的访问。

## 5. 文档与范围

- 更新 `docs/zh/design/pausable_forward.md` 一小节指向本开关。
- 不强制改现网 lab_practice YAML（默认已等价）。
- 异构 `phase_order` 与本开关正交；本设计不改 hetero。

## 6. 非目标 / 不做

- 不按 processor 粒度分别开关。
- 不把 `propagate` 做成环境变量主入口。
- 不在本任务实现 checkpoint resume。
