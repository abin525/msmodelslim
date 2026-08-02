# 多卡量化验收测试目录（quant_multicard_verify）

> 用途：多卡（DP）量化验收场景的配置、基准脚本与结果归档。
> 验收口径：**整流程 wall-clock 加速比**（1 卡基线 t1 / N 卡耗时 tN），
> 区别于 DTS 调度器内部日志的 exec_s/wall 加速比。

## 目录结构

<!-- markdownlint-disable MD013 -->
```text
quant_multicard_verify/
├── README.md                          # 本文件：目录导航 + 验收标准对照
├── ACCEPTANCE.md                      # 官方验收标准原文（任务范围/交付件/逐场景指标/完成标准）
├── scenes/                            # 每个验收场景一套：config + bench.sh
│   ├── scene1_qwen30b_w8a8_500/       # Qwen3-30B-A3B SmoothQuant+Histogram+GPTQ W8A8 500条
│   ├── scene2_qwen32b_w8a8_100/       # Qwen3-32B（dense）同方案 100条
│   └── scene4_minimax_w8a8_100/       # MiniMax-M2.5/M2.7 同方案 100条（静态方案）
├── common/
│   ├── bench_template.sh              # 通用 1/4/8 卡 wall-clock 加速比基准脚本
│   ├── download_models.sh             # ModelScope 模型下载脚本（4 个验收模型）
│   └── infer_compare_npu.py           # 量化产物精度对比脚本（NPU 推理：cosine/生成一致性）
├── result/                            # 验收结果（按场景归档）
│   ├── scene1/  scene2/  scene4/      # 各场景日志/CSV/结论（待填充）
│   └── archive/                       # 历史验证记录（重组前的原始结果）
└── archive/                           # 历史调试产物（仅供追溯，非验收入口）
    ├── configs/                       # 早期/调试配置（2layers 复现、w4a8 等）
    └── scripts/                       # 早期单场景脚本（已被 scenes/*/bench.sh 取代）
```
<!-- markdownlint-enable MD013 -->

## 验收标准对照

<!-- markdownlint-disable MD013 -->
| 场景 | 模型 | 方案 | 数据 | 验收指标 | 场景用途 | 配置 | 状态 |
|------|------|------|------|----------|----------|------|------|
| 1 | Qwen3-30B-A3B (MoE) | SmoothQuant+Histogram+GPTQ W8A8 | 500条 | 精度损失<1%；4卡≥2x；8卡≥4x | 综合验证 MoE 多卡算法正确性与加速比 | `scenes/scene1_qwen30b_w8a8_500/config.yaml` | ⏳ 待跑 |
| 2 | Qwen3-32B (dense) | 同上 | 100条 | 精度损失<1%；4卡≥1.2x；8卡≥2.4x | 综合验证 Dense 多卡算法正确性与加速比 | `scenes/scene2_qwen32b_w8a8_100/config.yaml` | ⏳ 待跑 |
| 3 | DeepSeek-V4-Flash (MoE) | SmoothQuant+GPTQ W4A16 | 100条 | 正常运行；4卡≥2x；8卡≥4x | 泛化验证 MoE 多卡算法正确性与加速比 | 待 W4A16 静态量化支持 | ⏸ 跳过 |
| 4 | MiniMax-M2.5/M2.7 (MoE) | SmoothQuant+Histogram+GPTQ W8A8 | 100条 | 正常运行；4卡≥2x；8卡≥4x | 泛化验证 MoE 多卡算法正确性与加速比 | `scenes/scene4_minimax_w8a8_100/config.yaml` | ⏳ 待跑 |
| 5 | Qwen3-30B-A3B (MoE) | SmoothQuant+GPTQ W4A16 | 100条 | 精度损失<1%；4卡≥2x；8卡≥4x | 综合验证 MoE SmoothQuant+GPTQ 多卡正确性与加速比 | 待 W4A16 静态量化支持 | ⏸ 跳过 |
<!-- markdownlint-enable MD013 -->

> 官方验收标准原文（任务范围/交付件/逐场景指标/完成标准）见 [ACCEPTANCE.md](ACCEPTANCE.md)。
>
> 说明：
>
> - 场景 3/5 依赖 W4A16 静态量化（部署 IR `AutoFakeQuantLinear` 目前缺
>   `(float act, int4 weight)` 组合），暂跳过，待实现后补齐。
> - 精度损失<1% 的验收口径：任务准确率对比（仓库 `precision_tool/`，boolq/ceval 等）。

## 如何下载模型（ModelScope）

先安装依赖：`pip install modelscope`，然后执行（默认下载全部 4 个模型到 `$HOME/enjun/models/`）：

```bash
bash test/quant_multicard_verify/common/download_models.sh          # 全部模型（scene1/2/3/4）
bash test/quant_multicard_verify/common/download_models.sh scene1   # 只下载场景1（Qwen3-30B-A3B）
bash test/quant_multicard_verify/common/download_models.sh scene4   # 场景4 默认（MiniMax-M2.7）
bash test/quant_multicard_verify/common/download_models.sh minimax2.5  # 场景4 备选（MiniMax-M2.5）
```

自定义存放目录用 `MODEL_DIR=/data/models bash .../download_models.sh`（默认与
`scenes/*/bench.sh` 的 `MODEL_PATH` 约定一致：`$HOME/enjun/models`）。脚本基于
`snapshot_download` 支持断点续传；模型仓库对应关系见脚本头部注释。

## 如何跑一个场景（示例：场景 1）

```bash
cd <项目根目录>
# 1卡基线 + 4卡 + 8卡 全跑（wall-clock 计时，结果写入 SAVE_BASE/bench_result.txt）
bash test/quant_multicard_verify/scenes/scene1_qwen30b_w8a8_500/bench.sh

# 只跑单卡基线（先确认基线再对比）
bash test/quant_multicard_verify/scenes/scene1_qwen30b_w8a8_500/bench.sh --1card-only

# 自定义模型路径 / 产物目录
MODEL_PATH=/data/models/Qwen3-30B-A3B \
SAVE_BASE=~/output/scene1-bench \
bash test/quant_multicard_verify/scenes/scene1_qwen30b_w8a8_500/bench.sh
```

`common/bench_template.sh` 支持的环境变量见脚本头部注释（DEVICE_1CARD / DEVICE_4CARD /
DEVICE_8CARD / RUN_1CARD / RUN_4CARD / RUN_8CARD / CORES_PER_RANK 等）。

## 精度对比

量化完成后，用 `common/infer_compare_npu.py` 对比原始与量化模型：

```bash
python3 test/quant_multicard_verify/common/infer_compare_npu.py \
    --model_path ~/enjun/models/Qwen3-30B-A3B \
    --quant_path ~/enjun/models/out/scene1-qwen30b-w8a8-500/1card_baseline \
    --device npu:0,1,2,3 \
    --max_new_tokens 32
```

正式验收精度（任务准确率，损失<1%）建议用仓库 `precision_tool/`。

## 历史记录

- `result/archive/run_log.md`：重组前的完整运行记录（用例 1-5，含 HCCL 死锁修复过程）
- `result/archive/layer_timing_4card.csv`：用例 1 每层 DTS 耗时明细（参考用，非验收口径）
- `result/archive/quant_deepseek_v4_flash_w8a8.log`：DeepSeek W8A8 原始日志

## 已知事项

1. **基线必须用完整层数**：早期 `scene1_..._1card.sh` 用的 2 层配置不能作为验收基线，
   验收基线与多卡必须用同一份 config（`bench_template.sh` 已保证）。
2. **多卡绑核**：多卡时父进程不 taskset，各 rank 在 HCCL init 后自行绑核
   （`MSMODELSLIM_CORES_PER_RANK`，默认 64 核/rank）。
3. **HCCL 超时**：`HCCL_CONNECT_TIMEOUT=600` 为默认；若仍出现 `EI0006` socket 超时，
   优先排查集体通信参与不一致（MoE 稀疏激活下某 rank 未参与 all_gather），而非单纯调大超时。
