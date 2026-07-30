# 特性 1：调度等价性验证（重构前 vs 重构后）

**日期**: 2026-07-30  
**节点**: `dev-123-ms`  
**口径**: **同一 YAML**，对比  
- 重构前：`ec13a3f`（`feat/pipeline-generator` 与 master 的 merge-base）  
- 重构后：`feat/pipeline-generator` @ `0c5a5ba`  
判据：`quant_model_weights*.safetensors` **SHA256 bit-exact**。

> 更正：此前 P1-VLM 仅做过「同代码双跑自洽」，**不算**调度等价。本报告以下结果均为跨 commit 对照。

## 一、配置（两边共用，无 `runner.propagate` 对象字段，保证 baseline 可解析）

| Case | 配置 | 模型 |
|------|------|------|
| P1-LLM | `lab_practice/equiv/equiv_dense_w8a8.yaml` | Qwen3-0.6B（`--model_type Qwen3-4B`） |
| P1-VLM | `lab_practice/equiv/equiv_vl_w8a8.yaml` | Qwen3-VL-4B-Instruct |
| P1-SD | `lab_practice/equiv/equiv_sd_w8a8.yaml` | Qwen-Image-Edit-2509（见第三节） |

## 二、结果

| Case | 重构前 | 重构后 | SHA256 | 结果 |
|------|--------|--------|--------|------|
| **P1-LLM** | `ec13a3f` SUCCESS | `0c5a5ba` SUCCESS（日志含 `Runner propagate=True`） | `00001-of-00001`=`96322c27…f89d372e` | ✅ **MATCH** |
| **P1-VLM** | `ec13a3f` SUCCESS | `0c5a5ba` SUCCESS（`Runner propagate=True`） | `00001`=`8c78cf14…8626dd`，`00002`=`8a1ec506…8ac9d4` | ✅ **MATCH** |
| **P1-SD** | 未完成 | 未完成 | — | ⏳ 环境缺 `qwenimage_edit`（MindIE-SD） |

### 日志 / 产物

| Case | 重构前 | 重构后 |
|------|--------|--------|
| P1-LLM | `/tmp/p1-llm-baseline[.log]` | `/tmp/p1-llm-refactor[.log]` |
| P1-VLM | `/tmp/p1-vlm-baseline[.log]` | `/tmp/p1-vlm-refactor[.log]` |

## 三、P1-SD 阻塞说明

量化加载 Qwen-Image-Edit 时需要推理工程模块 `qwenimage_edit`：

```text
InvalidModelError: 从仓库加载 qwenimage_edit 失败 … No module named 'qwenimage_edit'
```

当前 `dev-123` 仅有权重 `/data/models/Qwen-Image-Edit-2509`，无 MindIE-SD / `qwenimage_edit` 包。  
**非 Runner 调度问题**；补齐依赖后应用同一 yaml 重跑 baseline vs 重构后对照。

## 四、结论

1. **P1-LLM / P1-VLM**：重构前后同配置权重 **bit-exact**，调度重构在 dense LLM 与 VLM 路径上等价。  
2. **P1-SD**：待 MindIE-SD 环境就绪后再验。  
3. 废弃「同 tip 双跑」作为 P1 等价证据。
