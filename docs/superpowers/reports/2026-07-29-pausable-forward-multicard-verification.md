# 特性 2：PausableForward 多卡验证报告

**日期**: 2026-07-29  
**执行者**: Auto  
**分支**: `feat/pausable-forward` @ `2ed0fc3`  
**节点**: `dev-123-ms`（CANN 8.5.0，`transformers==4.57.3`）

## 一、验证目的

确认 Adapter Bridge（`generated_forward_from` → `PausableForward`）在 **DP 多卡** 路径下可正常完成量化，且不因 worker 线程 / pre-hook 暂停机制与 `torch.distributed`（HCCL）冲突。

## 二、测试环境与配置

| 项 | 值 |
|----|-----|
| 物理 NPU | `ASCEND_RT_VISIBLE_DEVICES=0,3` |
| 逻辑设备 | `--device npu:0,1`（2 卡 DP） |
| 模型 | `/data/models/Qwen3-VL-4B-Instruct` |
| 配置 | `lab_practice/equiv/p2_vl_dp_w8a8.yaml`（`linear_quant`，exclude `*visual*`） |
| 校准集 | `calibImages`（2 张图） |
| 输出 | `/tmp/p2-vl4b-dp2` |
| 日志 | `/tmp/p2-vl4b-dp2.log` |

Adapter 路径：`Qwen3VLModelAdapter.generate_model_forward` → `generated_forward_from` → `PausableForward`。

## 三、测试项与结果

| 测试项 | 类型 | 测试目的 | 结果 |
|--------|------|----------|------|
| **P2-VL-DP2** | E2E | 2 卡 DP 下 PausableForward Bridge 量化跑通 | ✅ **SUCCESS**（约 4 min） |
| 设备确认 | 日志 | 确认实际使用 2 设备 | ✅ `using 2 devices: npu:0,1` |
| 权重 SHA256 | 对照 | 与此前单卡 tip 双跑（P1-VLM / equiv）产物 bit-exact | ✅ **MATCH** |

### SHA256

| 文件 | SHA256 |
|------|--------|
| `quant_model_weights-00001-of-00002.safetensors` | `8c78cf14a20c30cdee21aa8823ed53f3668b3720f9e5394bbcafb0029a8626dd` |
| `quant_model_weights-00002-of-00002.safetensors` | `8a1ec506cc7db9ed6444e124a1a4a691f60919d5da05458b35b6d2fd418ac9d4` |

与 2026-07-27 单卡 tip 双跑（`/tmp/p1-vl4b-run{1,2}`）一致。

### 关键日志摘录

```text
using 2 devices: npu:0,1
Processed 2 multimodal vlm samples
===========SUCCESS===========
```

## 四、结论

PausableForward 为 **每 rank 独立** 的 worker 线程 + hook，不跨卡共享会话状态；DP 跨卡同步仍由现有 Processor / Runner 负责。本次 **2 卡量化 SUCCESS**，且与单卡权重 **bit-exact**，说明多卡路径可用。

## 五、遗留

1. **P2-VL**（Bridge 迁移前 vs 迁移后 bit-exact）仍未跑，需固定 pre-Bridge 基点。
2. 未覆盖 4/8 卡；未覆盖 LLM / Omni（Omni 不在本特性迁移范围）。
