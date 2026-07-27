# 可控 Forward（PausableForward）与 Adapter Bridge

状态：特性 2 独立分支 `feat/pausable-forward`（源码 + 本文）。覆盖可控 forward、
Adapter Bridge；**依赖** 特性 1（Pipeline Generator / GeneratedRunner，见
`docs/superpowers/specs/2026-07-27-pipeline-generator-design.md`）。**不含**
checkpoint resume（后者仍在 `feat/generated-runner-schedule`）；**不含** 异构
校准（特性 3，见 `docs/superpowers/specs/2026-07-27-hetero-calibration-design.md`）。

特性边界与验证口径见
`docs/superpowers/specs/2026-07-27-pausable-forward-feature-design.md`；
三分支总计划见
`docs/superpowers/specs/2026-07-27-three-features-verification-plan.md`。

**Omni 模型**：不在特性 2 做 Adapter Bridge 迁移（MoE 权重键 / transformers 5.x
兼容未就绪）；Omni 保留手写 forward，仅在特性 3 做纯模态 hetero 最小验证。

相关实现：

- `msmodelslim/core/runner/pausable_forward.py`
- `msmodelslim/core/runner/generated_run.py`
- `msmodelslim/core/runner/run_protocol.py`
- `msmodelslim/core/runner/run.py`（`Run` + `RunGroup`）
- `msmodelslim/core/runner/generated_runner.py`（RunGroup 共享调度，无 checkpoint）
- 示例：`lab_practice/pausable_forward_vlm_minimal.py`
- UT：`test/cases/core/runner/test_pausable_forward.py` 等

checkpoint 扩展见分支 `feat/generated-runner-schedule` 中的
`run_checkpoint_phase1_adr.md`（本特性不依赖该文档合入）。

误差传播开关（`spec.runner.propagate`）与调度等价性验证见
`docs/superpowers/specs/2026-07-25-runner-propagate-design.md`。

```yaml
spec:
  runner:
    type: layer_wise
    propagate: true   # 默认；false 时不 ReplaceOutput，关闭误差传播回写
```

# 旧写法仍合法：`runner: layer_wise`（隐含 propagate: true）


## 1. 问题与决策

旧的 layer-wise 路径要求 Adapter 手写 generator，逐层拆 `outputs[0]` 再喂下一层，
容易漏掉 rotary、mask、多模态 fusion、deepstack 等 **块间真实逻辑**。

**决策：** 不重写模型内部调度。在后台线程跑模型自己的 **native `forward`**，用
`forward_pre_hook` 在匹配 block **执行前**暂停，把控制权交给主线程；主线程校准后
可继续真实执行，或替换该 block 的输出后再 resume。后续仍走真实模型代码路径。

公开心智模型：

```text
Adapter
  └─ ForwardInvocation  +  TargetPlan          ← Adapter Bridge 契约
       └─ GeneratedForwardBridge
            └─ PausableForward                 ← 可控 forward 内核
                 └─ Run / RunGroup             ← 事件、决策、样本 barrier
```

## 2. Adapter Bridge 是什么

**Adapter Bridge** 不是单独一个类名，而是 Adapter 与 Runner 之间的**公开契约层**
的统称。它把「怎么调模型、在哪里停」与「Runner 如何消费 `ProcessRequest`
generator」接起来，避免 Adapter 直接碰 hook/线程，也避免再搞第二套调度模型。

由三块组成：

| 组件 | 职责 | 不做什么 |
|------|------|----------|
| `ForwardInvocation` | 一次 native 调用：`module`、args/kwargs、可选 `on_pause` | 不管 pause 策略 |
| `TargetPlan` | stage、`pause_at`、name_prefix、branch、超时 | 不管具体输入张量 |
| `GeneratedForwardBridge` | 接到 `PausableForward`；对外保留 `next/send/throw/close`；新路径另有 `send_decision` | 不调度 Processor |

组装入口：

- `generated_forward_from(invocation, plan)` → `GeneratedForwardBridge`
- `pausable_generated_forward_func(...)` → Bridge 的薄包装（内部仍是
  Invocation + Plan），**不再形成第二套调度模型**

兼容：

- 旧 Adapter 若仍返回兼容的 `Generator[ProcessRequest, Any, None]`，`Run` 仍可消费
- 新 Adapter 应返回 Bridge（或等价 compatible generator）
- legacy：`send(None)` ≡ Continue；新路径用 `send_decision(Continue |
  ReplaceOutput | Cancel)`，避免 `None` 与「替换为 None」歧义

已迁移示例：

- Qwen3：`pause_at="class:*DecoderLayer"`，`branch="text"`
- Qwen3-VL：`pause_at=["visual", Qwen3VLTextDecoderLayer]`，`name_prefix="model"`，
  `on_pause` 做层权重 materialize

## 3. PausableForward（可控 forward 内核）

### 3.1 单样本控制流

```text
gen = pausable_forward(model, forward_kwargs=..., pause_at=...)
req = next(gen)          # worker 停在 block 入口；req 含 live args/kwargs
out = processors(req)    # 主线程校准
gen.send(out)            # 注入为 block 输出（或 Continue），再 resume
```

### 3.2 内部机制

1. 启动时按 `pause_at` 给匹配 module 挂 **shared forward patch** + **pre-hook**
2. worker 线程执行 `module(*args, **kwargs)`；hook 只响应 **本 worker 线程**
3. 暂停时将 `PauseCapture` 放入 queue；主线程 `yield ProcessRequest`
4. **ReplaceOutput**：按 **block 输入** 的 device/dtype 对齐后 skip，短路真实
   `forward`（模块可能已被 offload 到 meta，不能按参数对齐）
5. **Continue**：不 skip，执行真实 block
6. consumer 关闭 / 提前结束：`_StopForward` 解开 worker，避免跑完 lm_head 等尾部

多校准样本可并发驱动同一 model：skip 存在 **thread-local**；patch 用 **owners
引用计数**。主线程对「当前已交出的 module」再调 `forward` 时不重入 pause。

配置与输入刻意分离：

- 配置（构造 / 关键字）：`pause_at`、`name_prefix`、`on_pause`、超时、`run_id` /
  `sample_id`
- 输入（`__call__`）：`forward_kwargs` / `forward_args`，避免与配置参数撞名

### 3.3 `pause_at`（PauseSpec）

- `nn.Module` 子类 → `isinstance`（含子类）
- `"class:<glob>"` → 类名 glob（如 `class:*DecoderLayer`）
- 其它字符串 → 限定名路径 glob（如 `visual`、`language_model.layers.*`）
- glob 语义：`fnmatch`；`*` 可跨 `.`

### 3.4 驻留 / 懒加载约定

整次 forward 一次跑完，因此：

- **所有 pause 目标在 generator 启动时必须已在 module 树中**
- 中途对 `ModuleList` `append` 会触发
  `RuntimeError: dictionary changed size during iteration`

省显存模式（placeholder + in place）：

1. 先用 cheap `meta` placeholder 填满稳定大小的 `ModuleList`
2. 在 `on_pause` 里对当前 block **原地 materialize** 权重
3. `send` 短路该 block 的 `forward` 时，worker 不必真正执行该层权重；Processor
   在主线程看到的是已就绪 module

Qwen3-VL Adapter 已按此模式接入。

## 4. 与 Run 层的边界

`Run` 消费 compatible generator / Bridge，对外事件与决策见 `run_protocol`：

- 事件：`TargetReached` / `RunCompleted` / `RunFailed`
- 决策：`Continue`、`ReplaceOutput(value)`、`Cancel(reason)`
- `Continue` 与 `ReplaceOutput(None)` **语义不同**；后者只替换 module 输出，
  不表达输入替换

边界：

- Adapter / Processor **不接触** input injection
- 仅 `RunGroup.inject_inputs` → Bridge → `PausableForward.inject_inputs`（供
  resume 恢复可信 `input.pt`）
- `_SharedForwardPatch`、worker identity、skip map、hook 引用计数均为
  **PausableForward 私有实现**，不进入 Adapter 协议，也不进入 `RunGroup` 公共 API

`Run` / `RunGroup` 只管理样本 lane 与严格 barrier，不序列化任意组件状态，也不理解
量化 IR 或保存格式。

## 5. 与 checkpoint ADR 的裁剪关系

本文只覆盖：

- native 暂停与输出替换
- 多 lane 安全 hook / patch
- Adapter Bridge 契约

下列内容属于后续 checkpoint 特性（`feat/generated-runner-schedule`），**不属于**本特性：

- latest-only checkpoint capsule（`manifest.json` + 滚动 `input.pt`）
- AscendV1 incremental Saver
- Processor `REPLAY` / `RESTORE_OUTPUT`
- 指纹、lease、COMPLETED 校验
- CLI/YAML `--checkpoint-dir` / `--resume`

## 6. Adapter 接入清单

1. 在 `generate_model_forward` 中组装 `ForwardInvocation` + `TargetPlan`，返回
   `generated_forward_from(...)`
2. 选择稳定、可指纹化的 `pause_at` / `stage` / `branch` / `name_prefix`
3. 需要懒加载时：启动前保证 ModuleList 尺寸稳定；用 `on_pause` 原地 materialize
4. 需要稳定 TargetPlan 指纹时，可实现 `checkpoint_target_plan_identity()`（供后续
   resume 使用；本特性运行时不依赖）
5. 不要在 Adapter 里直接操作 hook、patch 或 `inject_inputs`

## 7. 最小示例

```python
from msmodelslim.core.runner.pausable_forward import pausable_forward

gen = pausable_forward(model, forward_kwargs=batch, pause_at=["visual", FakeDecoderLayer])
try:
    while True:
        req = next(gen)
        out = req.module(*req.args, **req.kwargs)
        gen.send(out)
except StopIteration:
    pass
```

推荐生产路径使用 Adapter Bridge：

```python
from msmodelslim.core.runner.generated_run import (
    ForwardInvocation,
    TargetPlan,
    generated_forward_from,
)

return generated_forward_from(
    ForwardInvocation.from_inputs(model, inputs),
    TargetPlan(stage="process", pause_at="class:*DecoderLayer", branch="text"),
)
```
