# 三特性阶段性验证报告

**日期**: 2026-07-27  
**执行者**: Auto  
**分支 / 工作树**: `feat/pausable-forward` @ `27a8f93`（本地）；dev-123 基于 `e401d879` + sync patch（含 VL hetero opt-in、memory 修复、设计文档、Omni 回退后状态）  
**节点**: `dev-123-ms`，`transformers==4.57.3`

## 一、修改摘要

1. **回退** Qwen2.5-Omni / Qwen3-Omni 原生 PausableForward 改造，恢复手写 forward + `dual_forward`
2. 删除 omni-native-forward 设计文档与 `omni_qwen3_smoke_w8a8.yaml`
3. 新增特性 1/2/3 独立设计稿与验证总计划
4. Qwen3-Omni README 明确推荐 `transformers==4.57.3`
5. Qwen3-VL 保留 `HeterogeneousScheduleOptionalInterface` opt-in（供特性 3）

## 二、Case 结果

| Case ID | 模型 | 目标 | 结果 | 耗时（约） | 日志 |
|---------|------|------|------|------------|------|
| P1-VLM | Qwen3-VL-4B-Instruct | tip 双跑 SHA256 自洽 | ✅ MATCH（2 分片） | ~8+8 min | `/tmp/p1-vl4b-run{1,2}.log` |
| P3-Omni-min | Qwen2.5-Omni-7B | hetero 跑通（tf 4.57.3） | ✅ SUCCESS | ~8 min | `/tmp/p3-omni25-hetero-smoke.log` |
| P3-VL | Qwen3-VL-4B-Instruct | hetero 跑通（纯文/图文） | ✅ SUCCESS | ~8 min | `/tmp/p3-vl4b-hetero-smoke.log` |
| P1-LLM | — | tip vs baseline bit-exact | ⏳ 未跑 | — | — |
| P1-SD | — | tip vs baseline bit-exact | ⏳ 未跑 | — | — |
| P2-VL | Qwen3-VL Bridge 迁移前后 | pre vs post bit-exact | ⏳ 未跑（需拆分特性 2 分支后对比） | — | — |

### P1-VLM SHA256

| 文件 | run1 / run2 |
|------|-------------|
| `quant_model_weights-00001-of-00002.safetensors` | `8c78cf14a20c30cdee21aa8823ed53f3668b3720f9e5394bbcafb0029a8626dd` |
| `quant_model_weights-00002-of-00002.safetensors` | `8a1ec506cc7db9ed6444e124a1a4a691f60919d5da05458b35b6d2fd418ac9d4` |

**说明**：本次为 **当前 tip 双跑自洽**，尚未相对「Runner 重构前」baseline 做跨 commit bit-exact。完整特性 1 验收仍需 P1-LLM / P1-SD，以及对 master 基点的对照。

配置：`lab_practice/equiv/equiv_vl_w8a8.yaml`（`propagate: true`），calib=`calibImages`，输出 `/tmp/p1-vl4b-run{1,2}`。

### P3-Omni-min（特性 3）

- 模型：`/home/hongchuan/models/Qwen2.5-Omni-7B`
- YAML：`lab_practice/equiv/omni_hetero_smoke_w8a8.yaml`
- Calib：`calibHetero`（纯图 / 纯音频 / 图+音+视频）
- 输出：`/tmp/p3-omni25-hetero-smoke`（约 11G，3 分片）
- 异构证据：
  - `phase_order=['audio_tower', 'visual', 'model.layers.*']`
  - `audio_tower`：lanes=`sample-1,2`，**parked=`sample-0`**
  - `visual`：lanes=`sample-0,2`，**parked=`sample-1`**

### P3-VL（特性 3）

- 模型：`/data/models/Qwen3-VL-4B-Instruct`
- YAML：`lab_practice/equiv/vl_hetero_smoke_w8a8.yaml`
- Calib：`calibHeteroVL`（纯文本 / 图文 / 图文）
- 结果：SUCCESS；`phase_order=['model.visual', 'model.language_model.layers.*']`
- **注意**：本次三条样本均进入 `model.visual` cohort（`parked=()`），文本样本未触发 park——可能因 VL Adapter 对纯文本仍 pause `visual`。跑通目标已达成；更强 park 证据以 Omni case 为准。

## 三、遗留问题

1. **分支拆分未做**：`feat/pipeline-generator` / `feat/pausable-forward` / `feat/hetero-calibration` 仍混在当前分支；`git push` 至 gitcode 因网络失败（443 超时）。
2. **P1 完整验收未完成**：缺 LLM/SD；缺相对 refactor 前 baseline 的 SHA256。
3. **P2 未独立验证**：需固定 pre-Bridge VL Adapter 基点后再迁 Bridge 对照。
4. **Qwen3-Omni**：保持 `transformers==4.57.3`；未做四模态 / 5.x E2E。
5. **P3-VL park 语义**：纯文本是否应跳过 `visual`，需后续核对 Adapter pause 列表。

## 四、下一步建议

1. 网络恢复后 `git push origin feat/pausable-forward`
2. 按总计划 §2.1 拆三分支提 MR
3. 补跑 P1-LLM（及可选 P1-SD）相对 baseline bit-exact
4. 特性 1/2 合入后再开特性 3 独立分支完善 VL park 行为
