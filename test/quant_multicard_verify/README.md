# 验收测试（Acceptance Tests）

本目录包含 msmodelslim 量化功能的 5 个验收场景的测试配置和脚本，覆盖主流模型和量化方案。

## 目录结构

```
test/quant_multicard_verify/
├── README.md                              # 本文件
├── configs/                               # 验收场景专属 YAML 量化配置
│   ├── qwen3-30b-a3b-w8a8-500.yaml        # 场景1：Qwen3-30B-A3B W8A8（500条）
│   ├── qwen3-32b-dense-w8a8-100.yaml      # 场景2：Qwen3-32B W8A8（100条）
│   ├── deepseek_v4_w4a16-100.yaml         # 场景3：DeepSeek-V4-Flash W4A16（100条）
│   ├── minimax_m27_w8a8-100.yaml          # 场景4：MiniMax-M2.7 W8A8（100条）
│   └── qwen3-30b-a3b-w4a16-100.yaml       # 场景5：Qwen3-30B-A3B W4A16（100条）
└── scripts/                               # 执行脚本
    ├── run_all.sh                          # 全量执行入口
    ├── scenario1_qwen3_30b_a3b_w8a8.sh    # 场景1
    ├── scenario2_qwen3_32b_w8a8.sh        # 场景2
    ├── scenario3_deepseek_v4_w4a16.sh     # 场景3
    ├── scenario4_minimax_m27_w8a8.sh      # 场景4
    └── scenario5_qwen3_30b_a3b_w4a16.sh   # 场景5
```

## 验收场景一览

| 场景 | 模型 | 量化方案 | 数据集 | 配置文件 | 依赖 transformers |
|------|------|---------|--------|---------|-----------------|
| 1 | Qwen3-30B-A3B | SmoothQuant+Histogram+GPTQ W8A8 | 500条 | `qwen3-30b-a3b-w8a8-500.yaml` | ==4.51.0 |
| 2 | Qwen3-32B | SmoothQuant+Histogram+GPTQ W8A8 | 100条 | `qwen3-32b-dense-w8a8-100.yaml` | ==4.51.0 |
| 3 | DeepSeek-V4-Flash | QuaRot+SmoothQuant+W4A16 SSZ | 100条 | `deepseek_v4_w4a16-100.yaml` | ==4.48.2 |
| 4 | MiniMax-M2.7 | QuaRot+LinearQuant W8A8 Dynamic | 100条 | `minimax_m27_w8a8-100.yaml` | ==4.57.1 |
| 5 | Qwen3-30B-A3B | SmoothQuant+W4A16 SSZ | 100条 | `qwen3-30b-a3b-w4a16-100.yaml` | ==4.51.0 |

## 关联文件

本验收测试还依赖以下已创建的文件：

| 文件 | 说明 |
|------|------|
| `lab_calib/mix_calib.jsonl` | 校准数据集（仓库已有，无需额外生成） |
| `lab_practice/deepseek_v4/deepseek_w4a16.yaml` | DeepSeek-V4-Flash W4A16 官方配置 |
| `lab_practice/qwen3_moe/qwen3-30b-a3b-w4a16.yaml` | Qwen3-30B-A3B W4A16 官方配置 |

## 用法

### 全量执行

```bash
# 1. 设置量化环境变量（OMP/MKL 多线程配置，避免 CPU 线程竞争）
cd /path/to/msmodelslim
export OMP_NUM_THREADS=64
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export MKL_NUM_THREADS=64
export MKL_DYNAMIC=FALSE

# 2. 设置模型路径（只需设置需要测试的模型）
export QWEN3_30B_PATH=/path/to/Qwen3-30B-A3B
export QWEN3_32B_PATH=/path/to/Qwen3-32B
export DSV4_PATH=/path/to/DeepSeek-V4-Flash
export MINIMAX_PATH=/path/to/MiniMax-M2.7

# 3. 设置输出目录（可选，默认 test/quant_multicard_verify/output/）
export SAVE_BASE=/path/to/output

# 4. （可选）设置多卡设备，默认单卡 npu:0
# export DEVICE="npu:0,1,2,3"       # 4卡
# export DEVICE="npu:0,1,2,3,4,5,6,7"  # 8卡

# 5. 运行全量测试
bash test/quant_multicard_verify/scripts/run_all.sh
```

### 单个场景执行

```bash
# 先设置模型路径
export MODEL_PATH=/path/to/Qwen3-30B-A3B
export SAVE_BASE=/path/to/output

# （可选）设置多卡设备，默认单卡
# export DEVICE="npu:0,1,2,3"

# 执行场景1
bash test/quant_multicard_verify/scripts/scenario1_qwen3_30b_a3b_w8a8.sh
```

## 输出说明

每个场景量化完成后，结果保存在 `SAVE_BASE/<场景名>/` 目录下，包含：
- `quant_model_description.json` - 量化模型描述文件
- `quant_model_weight*.safetensors` - 量化模型权重文件
- `config.json` - 配置文件（含 `quantize` 字段标记量化类型）

## 精度验证

量化完成后，推荐使用 `mstool` 对比量化前后精度：

```bash
# 安装 mstool（参见 install-mstool skill）
mstool compare \
  --base_model ${MODEL_PATH} \
  --quant_model ${SAVE_PATH} \
  --dataset lab_calib/mix_calib.jsonl \
  --metrics accuracy
```

## 注意事项

1. **环境变量**：每次运行前必须设置 OMP/MKL 环境变量（OMP_NUM_THREADS=64, OMP_PROC_BIND=close, OMP_PLACES=cores, MKL_NUM_THREADS=64, MKL_DYNAMIC=FALSE），否则多核 CPU 上线程竞争会导致 GEMM 性能下降数十倍
2. **transformers 版本**：不同模型有特定的 transformers 版本要求，请确保环境安装正确版本
3. **NPU 资源**：默认使用单卡 NPU（`DEVICE="npu:0"`），多卡场景通过 `DEVICE` 环境变量指定设备列表，例如 `DEVICE="npu:0,1,2,3"` 使用 4 卡
4. **模型下载**：各模型需提前下载到本地，脚本不负责下载
5. **W4A16 量化**：W4A16 不在 `QuantType` 枚举中，必须通过 `--config_path` 指定 YAML 配置