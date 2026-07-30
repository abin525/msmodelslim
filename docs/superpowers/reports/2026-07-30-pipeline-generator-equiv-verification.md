# 特性 1：调度等价性验证（重构前 vs 重构后）

**日期**: 2026-07-30  
**节点**: `dev-123-ms`  
**口径**: **同一 YAML**，对比  
- 重构前：`ec13a3f`（`feat/pipeline-generator` 与 master 的 merge-base；worktree `/home/hongchuan/msmodelslim-p1-baseline`）  
- 重构后：`feat/pipeline-generator` @ `0c5a5ba`（worktree `/home/hongchuan/msmodelslim`）  
判据：`quant_model_weight*.safetensors` **SHA256 bit-exact**。

> 更正：此前 P1-VLM 仅做过「同 tip 双跑自洽」，**不算**调度等价。本报告以下结果均为跨 commit 对照。

## 一、配置（两边共用，无 `runner.propagate` 对象字段，保证 baseline 可解析）

| Case | 配置 | 模型 |
|------|------|------|
| P1-LLM | `lab_practice/equiv/equiv_dense_w8a8.yaml` | Qwen3-0.6B（`--model_type Qwen3-4B`） |
| P1-VLM | `lab_practice/equiv/equiv_vl_w8a8.yaml` | Qwen3-VL-4B-Instruct |
| P1-SD | `lab_practice/equiv/equiv_sd_w8a8.yaml` | Qwen-Image-Edit-2509 |

## 二、结果

| Case | 重构前 | 重构后 | SHA256 | 结果 |
|------|--------|--------|--------|------|
| **P1-LLM** | `ec13a3f` SUCCESS | `0c5a5ba` SUCCESS（`Runner propagate=True`） | `00001-of-00001`=`96322c27…f89d372e` | ✅ **MATCH** |
| **P1-VLM** | `ec13a3f` SUCCESS | `0c5a5ba` SUCCESS（`Runner propagate=True`） | `00001`=`8c78cf14…8626dd`，`00002`=`8a1ec506…8ac9d4` | ✅ **MATCH** |
| **P1-SD** | `ec13a3f` SUCCESS | `0c5a5ba` SUCCESS（`Runner propagate=True`，`visit (data-free)`） | 见下全文 | ✅ **MATCH** |

### P1-SD 权重哈希（全文）

```text
d720818f9bc8a0d9131094ac88d3948fc28ccfcb5901191cabe0e291fe00f1df  quant_model_weight_w8a8_dynamic.safetensors
```

两边一致；`quant_model_description_w8a8_dynamic.json` 亦 `cmp` 一致。

### 日志 / 产物

| Case | 重构前 | 重构后 |
|------|--------|--------|
| P1-LLM | `/tmp/p1-llm-baseline[.log]` | `/tmp/p1-llm-refactor[.log]` |
| P1-VLM | `/tmp/p1-vlm-baseline[.log]` | `/tmp/p1-vlm-refactor[.log]` |
| P1-SD | `/tmp/p1-sd-baseline[.log]`（NPU0） | `/tmp/p1-sd-refactor[.log]`（NPU3；含 `propagate=True`） |

## 三、P1-SD 环境

| 组件 | 路径 / 说明 |
|------|-------------|
| 权重 | `/data/models/Qwen-Image-Edit-2509` |
| 推理工程 | `/home/hongchuan/deps/Qwen-Image-Edit-2509-infer`（含 `qwenimage_edit`） |
| MindIE-SD | `/home/hongchuan/deps/MindIE-SD`（editable + `libPTAExtensionOPS.so`） |
| 环境脚本 | `tools/p1-sd-env.sh`（顺序：cann → `quant-env.sh` → `p1-sd-env.sh`） |

baseline 对照时设 `P1_SD_MSMODELSLIM_ROOT=/home/hongchuan/msmodelslim-p1-baseline`，避免 CANN namespace `msmodelslim` 抢先解析。

## 四、结论

1. **P1-LLM / P1-VLM / P1-SD**：重构前后同配置权重均为 **bit-exact MATCH**，调度重构在 dense LLM、VLM、SD 路径上等价。  
2. 废弃「同 tip 双跑」作为 P1 等价证据。
