# 特性 2：PausableForward 验证报告（更正）

**日期**: 2026-07-29（同日更正）  
**执行者**: Auto  
**分支**: `feat/pausable-forward` @ `92c405e`  
**节点**: `dev-123-ms`（CANN 8.5.0，`transformers==4.57.3`）

## 一、重要更正

此前将 `--device npu:0,1` 的 Qwen3-VL 跑通记为「2 卡 DP SUCCESS」**有误**。

`multimodal_vlm_modelslim_v1` **不支持** `device_indices`：会打 WARNING 后**忽略多卡参数，按单卡 `LayerWiseRunner` 执行**。

日志证据（`/tmp/p2-vl4b-dp2.log`）：

```text
INFO  - using 2 devices: npu:0,1
WARNING - Specifying device indices is not supported in multimodal_vlm_modelslim_v1 quant_service. Device indices will be ignored.
INFO  - Created runner LayerWiseRunner successfully
...
LoadProcessor(device=npu:0, ...)   # 全程仅 npu:0
===========SUCCESS===========
```

对应代码：`msmodelslim/core/quant_service/multimodal_vlm_v1/quant_service.py`（`device_indices is not None` → warning + ignore）。

因此该次 VL 结果只能证明：**PausableForward Bridge 在单卡 VLM 路径可跑通**；**不能**作为多卡证据。

## 二、有效结论（单卡 VLM）

| 测试项 | 类型 | 测试目的 | 结果 |
|--------|------|----------|------|
| **P2-VL-1card** | E2E | Qwen3-VL-4B + Bridge（`generated_forward_from`）单卡量化跑通 | ✅ **SUCCESS** |
| SHA256 自洽 | 对照 | 与此前 tip 单卡双跑产物一致 | ✅ **MATCH**（见下） |

| 文件 | SHA256 |
|------|--------|
| `quant_model_weights-00001-of-00002.safetensors` | `8c78cf14a20c30cdee21aa8823ed53f3668b3720f9e5394bbcafb0029a8626dd` |
| `quant_model_weights-00002-of-00002.safetensors` | `8a1ec506cc7db9ed6444e124a1a4a691f60919d5da05458b35b6d2fd418ac9d4` |

配置：`lab_practice/equiv/p2_vl_dp_w8a8.yaml`（名称含 dp 仅为历史命令；实际为单卡）。

## 三、多卡真实验收口径

| 路径 | 是否支持多卡 | 说明 |
|------|--------------|------|
| `multimodal_vlm_modelslim_v1`（Qwen3-VL 等） | ❌ | 忽略 `device_indices`，单卡 `LayerWiseRunner` |
| `modelslim_v1`（Qwen3 dense 等） | ✅ | 可走 `DpLayerWiseRunner`；Qwen3 Adapter 已迁 Bridge |

**PausableForward 多卡**应以 **`modelslim_v1` + Qwen3（已 `generated_forward_from`）** 在 2+ 卡上跑通为准；**尚未完成**。

## 四、遗留

1. **P2-LLM-DP2**：Qwen3 + `modelslim_v1`，`--device npu:0,1`，确认 `DpLayerWiseRunner` + PausableForward SUCCESS（及可选 vs 单卡 SHA256）。
2. **P2-VL**：Bridge 迁移前 vs 迁移后 bit-exact（需固定 pre-Bridge 基点）。
3. VLM 多卡本身不在本特性范围（quant_service 层限制）。
