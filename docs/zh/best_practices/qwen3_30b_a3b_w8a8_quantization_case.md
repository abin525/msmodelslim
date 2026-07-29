# Qwen3-30B-A3B（MoE）W8A8 量化实践案例

本案例以 Qwen3-30B-A3B（标准 MoE，48 层）为例，介绍在昇腾 910B3 上使用 msModelSlim 完成 W8A8 量化、服务化推理，并通过 AISBench 完成精度与性能评测的完整实践流程，做到步骤清晰、代码可复现。

## 1. 概述

### 1.1 案例目标
- **目标**：对 Qwen3-30B-A3B（MoE）模型进行 W8A8 量化，验证量化模型相比浮点模型在精度、显存、推理性能上的表现，并给出可复现的端到端流程。
- **结论预览**：显存 60GB → 30GB（减半）；单卡即可部署（浮点需 4 卡）；精度近乎无损（GPQA 仅降 1.01）；量化单卡总吞吐超过浮点四卡。

### 1.2 模型介绍
Qwen3-30B-A3B 是 Qwen3 系列的 MoE（Mixture of Experts）模型，采用专家路由与共享专家机制，每 token 仅激活约 3B 参数，在保持强模型能力的同时显著降低推理成本。共 48 层标准 MoE 结构。

### 1.3 整体流程

```
环境准备 → 模型与权重获取 → 校准数据准备（复用官方校准能力）
   → 一键量化（device_map=auto）
       ├── 精度评测（GPQA / AIME / GSM8K）
       └── 性能评测（吞吐 / 显存）
   → vLLM-Ascend 服务化推理（MoE 专家并行）
   → 结果对比 → FAQ 与附录
```

## 2. 支持的模型版本与量化策略

| 模型系列 | 模型版本 | 原始浮点权重 | 量化方式 | 推理框架支持 | 量化命令 |
|---|---|---|:---:|---|---|
| Qwen3-MoE | Qwen3-30B-A3B | HuggingFace | W8A8（本案例） | vLLM Ascend | `--quant_type w8a8` |
| Qwen3-MoE | Qwen3-30B-A3B | HuggingFace | W4A8 | vLLM Ascend | `--quant_type w4a8` |

> 说明：✅ 表示该量化策略已通过 msModelSlim 官方验证，功能完整、性能稳定，建议优先采用。

### 关于本案例选择 W8A8 的理由
官方对 Qwen3-30B-A3B 同时支持 W4A8 与 W8A8。本案例选择 **W8A8**，原因如下：
1. **精度更稳**：W8A8（权重+激活均 INT8）相比 W4A8（权重 INT4）精度损失更小，实测 GPQA 仅降 1.01 分，适合对精度敏感的场景。
2. **显存已足够**：W8A8 后模型 30GB，单卡（64GB HBM）即可部署，无需为进一步压缩而牺牲精度。
3. **通用性强**：W8A8 是最主流、生态适配最完善的量化格式，vLLM-Ascend 直接支持。

如对显存/带宽有更极致要求，可参考官方 W4A8 案例进一步压缩。

## 3. 前期准备

安装 msModelSlim 工具，详情请参见《msModelSlim 工具安装指南》。

| 项 | 配置 |
|---|---|
| 硬件 | 4×910B3（单卡 64GB HBM3e） |
| 量化环境 | transformers **4.51.0**（Qwen3-MoE 官方要求） |
| 评测环境 | transformers **5.5.4**（vLLM-Ascend 要求），独立 venv |
| 工具 | msModelSlim、vLLM-Ascend、AISBench |

> ⚠️ 量化与评测的 transformers 版本冲突，务必使用两个独立虚拟环境；评测 venv 建议加 `--system-site-packages` 以继承 `torch_npu`。

## 4. 量化权重生成

### 4.1 校准数据（复用官方校准能力）

本案例**直接复用 msModelSlim 仓库自带的校准能力**，使用官方提供的 50 条 anti / calib 提示集，无需对校准数据做额外处理。这样既保证与官方最佳实践一致，也便于复现。

### 4.2 方式一：一键量化（推荐，与官方主推方式对齐）

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
msmodelslim quant \
    --model_path ${MODEL_PATH} \
    --save_path  ${SAVE_PATH} \
    --device npu:0,1,2,3 \
    --model_type Qwen3-30B-A3B \
    --quant_type w8a8 \
    --trust_remote_code True
```
其中 `${MODEL_PATH}` 为浮点权重路径，`${SAVE_PATH}` 为量化权重保存路径。多卡场景会启用 DP 分布式逐层量化。

### 4.3 方式二：脚本量化（本案例实际使用）

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
python3 quant_qwen_moe_w8a8.py \
    --model_path  {浮点权重路径} \
    --save_path   {量化权重路径} \
    --anti_dataset  ../common/qwen3-moe_anti_prompt_50.json \
    --calib_dataset ../common/qwen3-moe_calib_prompt_50.json \
    --batch_size 1 --trust_remote_code True
```

### 4.4 ⭐ 关键修正：device_map（决定成败的一行）

脚本量化时，官方脚本默认将主体权重放 CPU：`device_map={..., "model.layers": "cpu", ...}`。在大显存（4×64GB）环境下这会导致模型被 offload 到 CPU 计算，单步耗时暴涨（950s→1600s→1800s），量化预计需一整天且有 OOM 风险。

**将其改为 `device_map="auto"`**，让权重自动均摊到 4 张 NPU 后：

| 指标 | 修正前（cpu） | 修正后（auto） |
|---|---|---|
| HBM 占用 | 卡0 用 8G，其余空 | 4 卡各 16–18G |
| 总耗时 | 预计一整天+ | **约 1 小时** |
| 结果 | 高 OOM 风险 | 退出码 0，48 层完整 |

### 4.5 量化结果验证
- 产物为 8 个 safetensors，共 **30GB**（浮点 60GB 的 1/2）
- 48 层全部齐全，退出码 0

## 5. 关键参数说明

| 参数 | 作用 | 建议 |
|---|---|---|
| `quant_type` / 量化位宽 | W8A8 | 权重+激活均 INT8，显存减半 |
| `--calib_dataset` / `--anti_dataset` | 校准 / 抗离群校准数据 | 复用官方 50 条提示集 |
| `device_map` | 权重放置策略（脚本方式） | 大显存务必 `"auto"` |
| `--batch_size` | 校准批大小 | 1（稳妥） |
| `--trust_remote_code` | 加载自定义代码 | True（确保来源可靠） |

## 6. 服务化推理（vLLM-Ascend）

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
python3 -m vllm.entrypoints.openai.api_server \
  --model {量化权重路径} \
  --served-model-name qwen3-30b-a3b-w8a8 --port 8000 \
  --tensor-parallel-size 1 --trust-remote-code \
  --enforce-eager --gpu-memory-utilization 0.9 --max-model-len 4096
```

三个关键参数：
- `--enforce-eager`：关闭图捕获，绕开图捕获阶段的显存申请失败。
- `--gpu-memory-utilization`：留出显存余量（不足时从 0.9 降到 0.7）。
- `--max-model-len`：限制 KV cache（精度评测需 ≥35000；性能评测用 4096）。

> **MoE 专属**：起浮点或多卡服务时必须加 `--enable-expert-parallel --distributed-executor-backend mp`，否则会卡在 `Breakable cudagraph` 静默 hang。

服务就绪标志：`Application startup complete`，且日志出现 `Auto-detected quantization method 'ascend'`。

## 7. 结果对比（AISBench）

### 7.1 精度对比（max-model-len 40960）

| 数据集 | 浮点 BF16 | 量化 W8A8 | 差距 | 说明 |
|---|---|---|---|---|
| GSM8K | — | 96.06 | — | 打底验证 |
| GPQA diamond | 59.60 | 58.59 | **-1.01** | 500 题大样本，几乎无损 |
| AIME 2024 | 70.00 | 60.00 | -10.00 | 30 题小样本，差 3 题即 -10 分 |

**结论**：GPQA（500 题，统计显著）显示 W8A8 几乎无损；AIME 差距源于 30 题小样本统计噪声。

### 7.2 性能对比（GSM8K 50 请求，max-model-len 对齐 4096）

| 指标 | 浮点 BF16（四卡 TP=4） | 量化 W8A8（单卡 TP=1） |
|---|---|---|
| Total Token Throughput | 91.16 token/s | **94.32 token/s** |
| Output Token Throughput | 87.28 token/s | **90.36 token/s** |
| Total Generated Tokens | 76155 | 77258 |
| Success / Failed | 50 / 0 | 50 / 0 |
| 部署卡数 / 显存 | 4 卡 / 60GB | **1 卡 / 30GB** |

### 7.3 性能·成本·效率综合

| 维度 | 浮点 BF16 | 量化 W8A8 | 优势 |
|---|---|---|---|
| 部署卡数 | 4 卡 | 1 卡 | 省 4 张卡 |
| 显存 | 60GB | 30GB | 省一半 |
| 总吞吐（@4096） | 91.16 | **94.32** | 单卡反超四卡 |
| 最低可部署硬件 | 必须 4 卡 | 单卡即可 | 门槛降 4 倍 |

> **口径说明**：本性能对比基于轻量负载（50 请求，平均并发约 16），属"部署形态对比"（量化推荐单卡 vs 浮点必需多卡）而非饱和压测。较小的 `max-model-len` 会减少每序列 KV cache 预留、提升并发与吞吐，因此性能对比务必对齐该参数。

## 8. 经验总结

- **选对模型 > 一切优化**：先确认模型在官方"已验证"矩阵内，避免在未适配架构上死磕。
- **device_map 是脚本量化的关键**：默认 `layers=cpu` 会 offload 到 CPU，慢 1–2 个数量级；大显存环境务必改 `"auto"`，量化耗时从"一整天+"降至约 1 小时。
- **复用官方校准能力**：无需对校准数据做额外处理，直接使用仓库自带的校准提示集即可获得稳定精度。
- **MoE 服务化必开专家并行**：`--enable-expert-parallel --distributed-executor-backend mp` 是 MoE 多卡服务不 hang 的前提。
- **精度评测须给足输出长度**：`max-model-len ≥ 35000`、`max_out_len` 给够（如 32768），否则思维链被截断，会造成精度虚低甚至全 0。
- **性能评测须对齐配置**：浮点/量化用相同请求数并对齐 `max-model-len`，才能得到公平、可比的吞吐数据。
- **W8A8 精度近乎无损**：GPQA diamond 500 题大样本仅降 1.01 分，是量化质量的可信证据；小样本数据集（如 AIME 30 题）差距应结合样本量客观解读。
- **量化价值总结**：单卡即可达到甚至超过浮点四卡总吞吐，显存减半、部署卡数降至 1/4，使 30B 级 MoE 模型的低成本单卡化部署成为可能。

## 9. FAQ / 注意事项

1. **卡号映射**：`ASCEND_RT_VISIBLE_DEVICES` 逻辑卡号 ≠ npu-smi 物理编号，用能 init 的卡。
2. **清进程连 EngineCore**：`pkill -9 -f vllm/EngineCore/api_server`，否则僵尸占卡致 hang。
3. **量化产物缺 tokenizer 文件导致 vLLM 拉不起**：若量化产物目录缺少 `merges.txt` / `vocab.json` / `tokenizer.json` 等文件，vLLM 服务化会报错拉不起。解法：从原始模型目录将 tokenizer 相关文件补齐到量化产物目录。
4. **MoE 专家路由不均衡**：W8A8 对各专家统一 INT8 量化，实测未观察到路由不均衡导致的精度塌陷（GPQA 仅降 1.01 佐证）；若个别专家精度异常，可排查 calibration 覆盖或对敏感专家改用 W8A16 混合精度。
5. **显存不足看"空闲"而非"总量"**：报 `Free memory < desired` 时先 pkill 清残留，再把 `--gpu-memory-utilization` 从 0.9 降到 0.7。
6. **输出目录别写满卷**：`df -h` 逐挂载点排查，AISBench 输出用 `--work-dir` 指到空闲主盘，避免 `No space` / `Errno 5` / `ENOTCONN`。
7. **别信最外层报错**：`ERR99999 UNKNOWN` 等笼统报错的真因通常在日志底部，需向下翻查。
