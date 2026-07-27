# Omni 原生 Forward 改造设计

## 背景

可控 Forward + pipeline generator 是调度器重构：应用层应复用模型原生
`forward`，由 `PausableForward` 在 block 入口暂停。异构校准集是独立新特性。

当前 Qwen2.5-Omni / Qwen3-Omni 适配器仍 *mimic* Thinker.forward（mask / RoPE /
scatter / 逐层喂入），与 VL（`generated_forward_from`）不一致。

## 决策（方案 A）

两个 Omni 的 `generate_model_forward` 改为：

```text
ForwardInvocation(module=thinker, forward_kwargs=样本字段, use_cache=False)
+ TargetPlan(pause_at=[audio_tower, visual, DecoderLayer], ...)
→ generated_forward_from(...)
```

- 删除手写 mimic 与 dual-visual monkeypatch。
- 原生对 image/video 各调一次 `visual` → 两次 `visual` pause（occurrence 对齐）。
- 保留 `HeterogeneousScheduleOptionalInterface`。
- `generate_model_visit` 与 forward 解耦，不强制对齐。

## 验证

1. **无损**：凡改动的适配器，改造前 vs 原生 forward，同配置权重 SHA256 MATCH。
   覆盖 Qwen2.5-Omni、Qwen3-Omni；（若 VL 仅加异构接口且不改 forward 语义，
   非异构配置下改前/改后 MATCH）。
2. **异构冒烟**：VL + Omni，异构校准集，跑通不报错（不要求与旧 dual-visual
   bit-exact）。

## 模型路径

- Qwen2.5-Omni-7B: `/home/hongchuan/models/Qwen2.5-Omni-7B`
- Qwen3-Omni-30B-A3B-Instruct: `/home/hongchuan/models/Qwen3-Omni-30B-A3B-Instruct`
  （ModelScope 下载；可用减层以加速 E2E）

## 非目标

- 异构结果与旧 dual-visual 手写路径 bit-exact。
- 改写 runner 内核（除非 occurrence 对齐发现缺口再最小修补）。
