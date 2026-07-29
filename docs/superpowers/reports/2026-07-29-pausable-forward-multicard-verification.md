# 特性 2：PausableForward 验证报告

**日期**: 2026-07-29  
**执行者**: Auto  
**分支**: `feat/pausable-forward` @ `7959c7c`（报告合入后更新 tip）  
**节点**: `dev-123-ms`（CANN 8.5.0，`transformers==4.57.3`）

## 一、VLM「多卡」试跑更正（无效）

`multimodal_vlm_modelslim_v1` **不支持** `device_indices`：警告后忽略，回退单卡 `LayerWiseRunner`。

```text
WARNING - Specifying device indices is not supported in multimodal_vlm_modelslim_v1 quant_service. Device indices will be ignored.
Created runner LayerWiseRunner successfully
```

该次 Qwen3-VL `--device npu:0,1` **不能**作为多卡证据；仅证明 Bridge **单卡**可跑通（SHA256 与 tip 单卡双跑 MATCH）。

## 二、有效：P2-LLM-DP2（真 2 卡 DP + PausableForward）

| 项 | 值 |
|----|-----|
| 目的 | 验证已迁 Bridge 的 Qwen3 Adapter 在 `modelslim_v1` **DpLayerWiseRunner** 下可跑通 |
| 物理 NPU | `ASCEND_RT_VISIBLE_DEVICES=0,3` |
| 逻辑设备 | `--device npu:0,1` |
| 模型 | `/data/models/Qwen3-0.6B`（`--model_type Qwen3-4B`，同架构 Adapter） |
| 配置 | `lab_practice/equiv/p2_llm_dp_w8a8.yaml` |
| 校准 | `lab_calib/boolq.jsonl`（50 条） |
| 输出 / 日志 | `/tmp/p2-llm06b-dp2` / `/tmp/p2-llm06b-dp2.log` |
| 耗时 | ~5.5 min（17:28 → 17:33） |

### 结果

| 检查点 | 证据 | 结果 |
|--------|------|------|
| 选用 DP Runner | `multi device configuration detected, using distributed layer-wise pipeline` | ✅ |
| 启动 2 进程 | `Starting distributed execution with 2 devices: [0, 1]` | ✅ |
| Rank 初始化 | `Rank 0/2 initialized on device 0 ... backend hccl` | ✅ |
| 跨卡任务 | `【DTS】 ... world_size=2 rank=0 ...` | ✅ |
| 分布式保存合并 | `DistributedAscendV1Saver` + `Merge ranks completed successfully` | ✅ |
| 量化结束 | `===========SUCCESS===========`，exit=0 | ✅ |

### SHA256

| 文件 | SHA256 |
|------|--------|
| `quant_model_weights-00001-of-00002.safetensors` | `3f1fe7b20b6eef286c38dc14f819d50b1df435e720af732f6d06761a2901db5c` |
| `quant_model_weights-00002-of-00002.safetensors` | `0ef55ac667ee878215a52ff9c2207546346190e4d51b40f9c91bbf9b1c65be89` |

## 三、单卡 VLM（P2-VL-1card，仍有效）

| 测试项 | 结果 |
|--------|------|
| Qwen3-VL-4B Bridge 单卡 SUCCESS | ✅ |
| SHA256 vs tip 双跑 | ✅ MATCH（`8c78cf14…` / `8a1ec506…`） |

## 四、结论

1. **VLM 路径无多卡**：quant_service 层限制，与 PausableForward 无关。  
2. **LLM `modelslim_v1` 路径真多卡可用**：Qwen3（`generated_forward_from` / PausableForward）+ `DpLayerWiseRunner` 2 卡 **SUCCESS**。  
3. PausableForward 为每 rank 独立 worker；DP 同步由现有 Runner/Processor/DTS 负责，本次未观察到死锁或超时。

## 五、遗留

1. **P2-VL 迁移对照**：Bridge 迁移前 vs 后 bit-exact（需固定 pre-Bridge 基点）。  
2. 未做 DP2 vs 单卡 SHA256 对照（可选）。  
3. 未覆盖 4/8 卡。
