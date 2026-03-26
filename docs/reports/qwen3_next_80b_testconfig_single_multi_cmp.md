# Qwen3-Next-80B-A3B：`test_config.yaml` 单卡 vs 多卡对比报告

## 测试目的

在相同量化策略与减层设置下，对比 **单卡** 与 **多卡（4×NPU）** 的墙钟耗时，并用 `mstool cmp` 校验导出权重是否一致。

## 配置与命令要点

| 项 | 值 |
|----|-----|
| 策略文件 | `/home/openmind/test_config.yaml`（`metadata.config_id`: `qwen3_next_80b_a3b_w4a8`，FlexSmooth + 组内 W8A8 / MoE W4A8 等） |
| 模型类型 | `Qwen3-Next-80B-A3B-Instruct` |
| 模型路径 | `/home/openmind/.local/models/Qwen3-Next-80B-A3B-Instruct` |
| 减层 | `MSMODELSLIM_NUM_HIDDEN_LAYERS=2` |
| 单卡 | `--device npu:0` |
| 多卡 | `--device npu:0,1,2,3` |
| 单卡输出目录 | `/home/openmind/.local/models/qwen3_80b_testconfig_cmp/single` |
| 多卡输出目录 | `/home/openmind/.local/models/qwen3_80b_testconfig_cmp/multi`（合并后权重在 `multi` 根目录；`rank_0` 在合并后可能无 safetensors，对比请以合并根目录为准） |

## 墙钟耗时

| 模式 | 墙钟时间 |
|------|----------|
| 单卡 `npu:0` | **515 s**（约 8.6 min） |
| 多卡 `npu:0–3` | **194 s**（约 3.2 min） |

## `mstool cmp` 结果

对比命令（合并后的多卡产物）：

```bash
mstool cmp /home/openmind/.local/models/qwen3_80b_testconfig_cmp/single \
           /home/openmind/.local/models/qwen3_80b_testconfig_cmp/multi
```

- **退出码**：0  
- **键集合**：两侧共同键 **12323**，无仅单侧存在的键  
- **张量差异**：报告中 **最大差异 / 平均差异均为 0**（与单卡结果一致）

## 备注

- 多卡日志中可能出现某层 `*self_attn*` include/exclude 未匹配的 WARNING；本次对比下 **合并产物与单卡仍一致**。若需消除 WARNING，可再核对分布式路径下模块命名与 pattern。
- 本报告对应一次实测环境结果；复现时请保持相同 `msmodelslim` 版本、依赖与 NPU 拓扑。
