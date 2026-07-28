# Qwen3-Omni-30B-A3B-Instruct W8A8 量化实践

## 简介

本文介绍如何使用 msModelSlim V1 一键量化能力，对 `Qwen3-Omni-30B-A3B-Instruct` 模型生成 W8A8 量化权重，并使用 vLLM Ascend 完成服务化部署和效果验证。

`Qwen3-Omni-30B-A3B-Instruct` 是 Qwen3-Omni 系列的多模态指令模型，支持文本、图像、音频和视频等输入场景。本文以该 Instruct 权重为对象，给出从一键量化到在线服务验证的端到端实践。

本文覆盖如下内容：

- 使用 msModelSlim 一键生成 AscendV1 格式 W8A8 权重；
- 说明 Qwen3-Omni W8A8 量化配置中的关键参数；
- 使用 vLLM Ascend 分别启动浮点模型和量化模型服务；
- 使用 AISBench 的 Video-MME 和 VocalSound 内置任务对比量化前后精度；
- 使用 AISBench 的 TextVQA 内置任务对比显存、KV Cache、吞吐和时延。

本文使用 Instruct 权重，不使用 Thinking 权重。服务为 Thinker-only 模式：支持文本、图像、音频和视频输入，输出文本；本文不验证自然语音输出。

## 使用前准备

### 环境要求

本文验证环境如下，实际使用时请根据环境记录对应版本。

| 项目                | 版本或配置                        |
| ----------------- | ---------------------------- |
| 硬件                | 2 x Ascend 910，单卡 64 GiB HBM |
| Python            | 3.12.13                      |
| msModelSlim       | 26.0.0                       |
| Transformers      | 4.57.3                       |
| qwen-omni-utils   | 0.0.9                        |
| torch / torch_npu | 2.10.0 / 2.10.0              |
| vLLM Ascend       | 0.21.0                       |
| 服务并行方式            | TP2 + Expert Parallel        |

Qwen3-Omni 量化依赖 `transformers==4.57.3`。如果部署环境中已有其他 Transformers 版本，建议为量化单独创建 Python 虚拟环境，避免影响已有推理环境。

### 路径约定

本文使用如下环境变量表示模型、量化产物、数据集和 AISBench 目录。请根据实际环境替换路径。

```bash
export WORK_ROOT=/path/to/qwen3_omni
export MODEL_PATH="${WORK_ROOT}/models/Qwen3-Omni-30B-A3B-Instruct"
export QUANT_PATH="${WORK_ROOT}/models/Qwen3-Omni-30B-A3B-Instruct-W8A8"
export DATASET_ROOT="${WORK_ROOT}/datasets"
export QUANT_VENV="${WORK_ROOT}/venvs/msmodelslim-qwen3-omni"
export AISBENCH_PATH="${WORK_ROOT}/benchmark"
export AISBENCH_VENV="${WORK_ROOT}/venvs/aisbench-qwen3-omni"
```

目录结构示例如下。

```text
${WORK_ROOT}/
├── models/
│   ├── Qwen3-Omni-30B-A3B-Instruct/        # 原始浮点权重
│   └── Qwen3-Omni-30B-A3B-Instruct-W8A8/   # msModelSlim 量化产物
├── venvs/
│   ├── msmodelslim-qwen3-omni/             # 量化环境
│   └── aisbench-qwen3-omni/                # AISBench 环境
├── datasets/                               # 下载后的原始数据
│   ├── Video-MME/
│   ├── audio_vocalsound_16k_subset/
│   └── textvqa_subset/
├── benchmark/                              # AISBench 源码仓
│   ├── ais_bench/datasets/
│   │   ├── Video-MME/
│   │   │   ├── videomme/test-00000-of-00001.parquet
│   │   │   └── video/*.mp4
│   │   ├── vocalsound/*.wav
│   │   └── textvqa/
│   │       ├── train_images/*.jpg
│   │       └── textvqa_json/textvqa_val.jsonl
│   └── outputs/default/<timestamp>/        # AISBench 结果目录
```

建议将上述变量写入环境脚本，并在新终端中通过 `source` 加载。公共文档中不要写入账号、IP、私有挂载路径或密钥。

## 快速开始

### 环境准备

本文参考 [msModelSlim 量化快速入门](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/quick_start/quantization_quick_start/) 组织环境准备流程。请先使用支持当前 NPU 和 CANN 版本的 vLLM Ascend 环境，并确认 `ffmpeg` 可用；基础环境安装方式可参考 [vLLM Ascend Quick Start](https://docs.vllm.ai/projects/ascend/en/latest/quick_start.html)。

vLLM Ascend 提供面向昇腾 NPU 的 vLLM 推理后端，官方容器镜像发布在 [vllm-ascend 官方镜像仓库](https://link.gitcode.com/?target=https%3A%2F%2Fquay.io%2Frepository%2Fascend%2Fvllm-ascend%3Ftab%3Dtags&from=https%3A%2F%2Fgitcode.com%2FAscend%2Fmsmodelslim%2Fblob%2Fmaster%2Fdocs%2Fzh%2Fquick_start%2Fquantization_quick_start.md&lang=zh&theme=white)，请按硬件、CANN 与 vLLM Ascend 版本选择匹配镜像。

镜像拉取示例如下，其中 `<TAG>` 请替换为官方镜像仓库中与本地环境匹配的版本。

```bash
docker pull quay.io/ascend/vllm-ascend:<TAG>
```

在 Debian/Ubuntu 容器中安装本文需要的系统工具：

```bash
apt-get update
apt-get install -y ffmpeg git-lfs unzip
```

为避免量化依赖影响部署环境，创建独立虚拟环境并安装 msModelSlim：

```bash
python3 -m venv "${QUANT_VENV}"
source "${QUANT_VENV}/bin/activate"

python -m pip install \
  "https://gitcode.com/Ascend/msmodelslim/releases/download/tag_MindStudio_26.0.0.B120_0012/msmodelslim-26.0.0-py3-none-any.whl"

python -m pip install \
  "transformers==4.57.3" \
  "qwen-omni-utils==0.0.9"

source <CANN_INSTALL_PATH>/set_env.sh
```

从 [Hugging Face](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) 或 [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-Omni-30B-A3B-Instruct) 下载原始浮点权重并保存到 `${MODEL_PATH}`。使用 ModelScope 命令行下载的示例如下：

```bash
python -m pip install modelscope
modelscope download \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --local_dir "${MODEL_PATH}"
```

Qwen3-Omni 的依赖和量化配置可参考 [Qwen3-Omni 量化示例](https://gitcode.com/Ascend/msmodelslim/tree/master/example/multimodal_vlm/Qwen3-Omni)。

### 执行一键量化

按照 [msModelSlim 一键量化指南](https://gitcode.com/Ascend/msmodelslim/blob/master/docs/zh/user_guide/feature_guide/quick_quantization_v1/usage.md) 执行 W8A8 量化：

```bash
msmodelslim quant \
  --model_path "${MODEL_PATH}" \
  --save_path "${QUANT_PATH}" \
  --device npu \
  --model_type Qwen3-Omni-30B-A3B-Instruct \
  --quant_type w8a8 \
  --trust_remote_code True
```

## 参数说明

### 一键量化命令参数

| 参数 | 说明 |
| --- | --- |
| `--model_path` | 原始浮点模型权重目录。 |
| `--save_path` | 量化权重保存目录。 |
| `--device` | 量化使用的设备，本文使用 `npu`。 |
| `--model_type` | 模型类型，本文为 `Qwen3-Omni-30B-A3B-Instruct`。 |
| `--quant_type` | 量化类型，本文使用 `w8a8`。 |
| `--trust_remote_code` | 是否信任模型仓中的自定义代码。Qwen3-Omni 需要设置为 `True`。 |

### 关键量化配置

一键命令会匹配 msModelSlim 最佳实践库中的 Qwen3-Omni W8A8 配置。关键配置如下。

| 配置项 | 说明 |
| --- | --- |
| `quant_type=w8a8` | 权重和激活采用 INT8 量化。 |
| `act.scope=per_token` | 激活按 token 动态量化，用于适配多模态输入的激活分布。 |
| `weight.scope=per_channel` | 权重按输出通道量化。 |
| `method=minmax` | 使用最小值/最大值确定量化范围。 |
| `exclude="*audio_tower*"` | 音频塔保持浮点，降低音频前端量化带来的精度风险。 |
| `dataset=calibVideos` | 使用 msModelSlim 随附的多模态校准样例。 |
| `ascendv1_saver` | 导出 AscendV1 格式权重，供昇腾推理框架加载。 |

## 服务化部署

### 公共环境配置

启动推理服务前，请退出量化虚拟环境，并加载 CANN 与 HCCL 相关环境变量。

```bash
type deactivate >/dev/null 2>&1 && deactivate
source <CANN_INSTALL_PATH>/set_env.sh

export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

FP 与 W8A8 服务应保持相同的 TP、EP、上下文长度、批处理上限、Graph 模式、缓存策略、显存比例、媒体目录和 API 模型名。两种服务不要同时占用同一组 NPU。

### 启动浮点服务

```bash
vllm serve "${MODEL_PATH}" \
  --served-model-name qwen3-omni-instruct \
  --trust-remote-code \
  --max-num-seqs 100 \
  --max-model-len 40960 \
  --max-num-batched-tokens 16384 \
  --tensor-parallel-size 2 \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --no-enable-prefix-caching \
  --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --gpu-memory-utilization 0.95 \
  --additional-config '{"weight_nz_mode":2}' \
  --allowed-local-media-path "${WORK_ROOT}" \
  --port 8000
```

### 启动 W8A8 服务

停止浮点服务并确认 8000 端口释放后，启动 W8A8 量化服务。

```bash
vllm serve "${QUANT_PATH}" \
  --served-model-name qwen3-omni-instruct \
  --quantization ascend \
  --trust-remote-code \
  --max-num-seqs 100 \
  --max-model-len 40960 \
  --max-num-batched-tokens 16384 \
  --tensor-parallel-size 2 \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --no-enable-prefix-caching \
  --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --gpu-memory-utilization 0.95 \
  --additional-config '{"weight_nz_mode":2}' \
  --allowed-local-media-path "${WORK_ROOT}" \
  --port 8000
```

W8A8 服务与 FP 服务的必要差异如下：

- FP 服务使用 `${MODEL_PATH}` 作为模型路径，不传入量化参数。
- W8A8 服务使用 `${QUANT_PATH}` 作为模型路径，并传入 `--quantization ascend`。

## 精度验证

### 安装 AISBench

[AISBench](https://github.com/AISBench/benchmark) 作为独立 API 客户端调用已经启动的 vLLM 服务。按官方方式从源码安装：

```bash
git clone https://github.com/AISBench/benchmark.git "${AISBENCH_PATH}"
python3 -m venv "${AISBENCH_VENV}"
source "${AISBENCH_VENV}/bin/activate"

python -m pip install -e "${AISBENCH_PATH}" --use-pep517
python -m pip install \
  -r "${AISBENCH_PATH}/requirements/api.txt" \
  -r "${AISBENCH_PATH}/requirements/extra.txt"
```

### 下载并处理评测数据

以下命令按照 AISBench 的 [Video-MME](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/videomme/README.md)、[VocalSound](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/vocalsound/README.md) 和 [TextVQA](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/textvqa/README.md) 目录要求准备数据。对应数据源为 [Video-MME](https://huggingface.co/datasets/lmms-lab/Video-MME)、[VocalSound](https://huggingface.co/datasets/maoxx241/audio_vocalsound_16k_subset) 和 [TextVQA](https://huggingface.co/datasets/maoxx241/textvqa_subset)。Video-MME 约 101 GB，请预留足够的下载和解压空间。

```bash
export AISBENCH_DATA_ROOT="${AISBENCH_PATH}/ais_bench/datasets"
export VIDEOMME_SOURCE="${DATASET_ROOT}/Video-MME"
export VOCALSOUND_SOURCE="${DATASET_ROOT}/audio_vocalsound_16k_subset"
export TEXTVQA_SOURCE="${DATASET_ROOT}/textvqa_subset"

mkdir -p "${DATASET_ROOT}" "${AISBENCH_DATA_ROOT}"
git lfs install

git clone https://huggingface.co/datasets/lmms-lab/Video-MME \
  "${VIDEOMME_SOURCE}"
git clone https://huggingface.co/datasets/maoxx241/audio_vocalsound_16k_subset \
  "${VOCALSOUND_SOURCE}"
git clone https://huggingface.co/datasets/maoxx241/textvqa_subset \
  "${TEXTVQA_SOURCE}"
```

Video-MME 也可从 [ModelScope 镜像](https://www.modelscope.cn/datasets/lmms-lab/Video-MME) 下载。AISBench 的 `videomme_gen` 读取 Parquet 和 MP4，当前不使用字幕。将视频分片解压后建立数据视图：

```bash
mkdir -p \
  "${VIDEOMME_SOURCE}/extracted/videos" \
  "${AISBENCH_DATA_ROOT}/Video-MME"

for archive in "${VIDEOMME_SOURCE}"/videos_chunked_*.zip; do
  unzip -q -n "${archive}" -d "${VIDEOMME_SOURCE}/extracted/videos"
done

ln -s "${VIDEOMME_SOURCE}/videomme" \
  "${AISBENCH_DATA_ROOT}/Video-MME/videomme"
ln -s "${VIDEOMME_SOURCE}/extracted/videos/data" \
  "${AISBENCH_DATA_ROOT}/Video-MME/video"
```

VocalSound 的 WAV 文件分布在五个 subset 中，文件名末尾包含类别。将它们汇总到 AISBench 读取目录：

```bash
mkdir -p "${AISBENCH_DATA_ROOT}/vocalsound"

find "${VOCALSOUND_SOURCE}"/subset{1,2,3,4,5} \
  -maxdepth 1 -type f -name '*.wav' \
  -exec ln -s -t "${AISBENCH_DATA_ROOT}/vocalsound" {} +
```

TextVQA 使用图片和 JSON/JSONL 标注。建立目录映射，并将标注中的相对图片路径替换为实际路径：

```bash
mkdir -p "${AISBENCH_DATA_ROOT}/textvqa/textvqa_json"

ln -s "${TEXTVQA_SOURCE}/train_images" \
  "${AISBENCH_DATA_ROOT}/textvqa/train_images"
find "${TEXTVQA_SOURCE}" -maxdepth 1 -type f \
  \( -name '*.json' -o -name '*.jsonl' \) \
  -exec ln -s -t "${AISBENCH_DATA_ROOT}/textvqa/textvqa_json" {} +

sed -i \
  "s#data/textvqa/train_images/#${AISBENCH_DATA_ROOT}/textvqa/train_images/#g" \
  "${AISBENCH_DATA_ROOT}/textvqa/textvqa_json/"*.json*
```

### 配置 AISBench 模型接口

按照 [vLLM Ascend 使用 AISBench](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/evaluation/using_ais_bench.html) 修改 AISBench 自带的两份模型配置。以下示例除模型路径做了泛化外，其余字段与本文实测配置一致。`path` 是原始模型目录的实际绝对路径，不能在 Python 文件中直接填写 shell 变量 `${MODEL_PATH}`；`model` 必须与 vLLM 的 `--served-model-name` 一致。

精度配置 `${AISBENCH_PATH}/ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_chat.py`：

```python
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.model_postprocessors import (
    extract_non_reasoning_content,
)

models = [
    dict(
        abbr="vllm-api-general-chat",
        api_key="",
        attr="service",
        batch_size=1,
        generation_kwargs=dict(ignore_eos=False, temperature=0),
        host_ip="localhost",
        host_port=8000,
        max_out_len=32768,
        model="qwen3-omni-instruct",
        path="/path/to/Qwen3-Omni-30B-A3B-Instruct",
        pred_postprocessor=dict(type=extract_non_reasoning_content),
        request_rate=0,
        retry=2,
        stream=False,
        trust_remote_code=False,
        type=VLLMCustomAPIChat,
        url="",
        use_timestamp=False,
    )
]
```

性能配置 `${AISBENCH_PATH}/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py`：

```python
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.model_postprocessors import (
    extract_non_reasoning_content,
)

models = [
    dict(
        abbr="vllm-api-stream-chat",
        api_key="",
        attr="service",
        batch_size=1,
        generation_kwargs=dict(ignore_eos=False, temperature=0),
        host_ip="localhost",
        host_port=8000,
        max_out_len=32768,
        model="qwen3-omni-instruct",
        path="/path/to/Qwen3-Omni-30B-A3B-Instruct",
        pred_postprocessor=dict(type=extract_non_reasoning_content),
        request_rate=0,
        retry=2,
        stream=True,
        trust_remote_code=False,
        type=VLLMCustomAPIChat,
        url="",
        use_timestamp=False,
    )
]
```

FP 和 W8A8 使用同一份 AISBench 配置；实际访问哪种权重由当前运行在 8000 端口的服务决定。

### 执行评测

FP 服务启动后执行：

```bash
source "${AISBENCH_VENV}/bin/activate"
cd "${AISBENCH_PATH}"

ais_bench --models vllm_api_general_chat \
  --datasets videomme_gen vocalsound_gen \
  --mode all --dump-eval-details
```

停止 FP 服务并按前文命令启动 W8A8 服务，再原样执行一次。AISBench 会在 `outputs/default/<timestamp>/` 下分别保存本次配置、日志、逐样本预测、原始评分和最终摘要。比较前应确认两次运行使用相同的数据快照和配置，且都完整生成两个数据集的汇总。

### 精度结果

本文验证结果如下。

| 数据集 | 样本数 | FP | W8A8 | W8A8 - FP | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| Video-MME Overall | 2700 | 65.56% | 65.74% | +0.18 pp | 通过 |
| VocalSound Accuracy | 20214 | 91.11% | 91.04% | -0.07 pp | 通过 |

两项全量评测的绝对差均小于 1 个百分点，未观察到明显的量化精度退化。Video-MME 的小幅上升和 VocalSound 的小幅下降均不足以证明模型能力发生变化，本文将结论表述为当前测试中 FP 与 W8A8 精度基本持平。

## 性能与显存验证

### 测试方法

本文按照 [vLLM Ascend 使用 AISBench](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/evaluation/using_ais_bench.html) 中的多模态性能评测方式，使用 `textvqa_gen_base64` 向在线服务发送图像与文本请求。该任务用于性能测量，不作为本文的精度验收数据集。

按 TextVQA 的 [AISBench 数据说明](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/textvqa/README.md) 准备数据，并将 `vllm_api_stream_chat.py` 中的服务地址、模型名、最大输出长度、batch size 和 temperature 设置为与精度配置相同，同时保留 `stream=True`。

FP 服务启动后执行：

```bash
source "${AISBENCH_VENV}/bin/activate"
cd "${AISBENCH_PATH}"

ais_bench --models vllm_api_stream_chat \
  --datasets textvqa_gen_base64 \
  --summarizer default_perf --mode perf
```

停止 FP 服务并启动 W8A8 服务后原样执行。两次运行应使用相同的 AISBench 配置和 TextVQA 数据，并分别记录其时间戳结果目录。

### 测试结果

本文结果来自 FP 与 W8A8 各一次完整运行，每次均完成 512 个请求，失败数为 0，最大并发为 1。

| AISBench 指标 | FP | W8A8 | W8A8 相对 FP |
| --- | ---: | ---: | ---: |
| Benchmark Duration | 125096.88 ms | 132774.13 ms | +6.14% |
| Request Throughput | 4.0928 req/s | 3.8562 req/s | -5.78% |
| Prefill Token Throughput | 3760.7248 token/s | 3571.7697 token/s | -5.02% |
| Output Token Throughput | 15.0204 token/s | 14.1744 token/s | -5.63% |
| Mean E2EL | 243.2 ms | 258.1 ms | +6.13% |
| Mean TTFT | 204.7 ms | 215.5 ms | +5.28% |
| Mean TPOT | 14.8 ms | 16.3 ms | +10.14% |

vLLM 启动输出中的显存与容量指标如下：

| 指标 | FP | W8A8 | 变化 |
| --- | ---: | ---: | ---: |
| 单卡模型权重占用 | 29.8346 GB | 15.7150 GB | -47.33% |
| 可用 KV Cache | 23.48 GiB | 37.82 GiB | +61.07% |
| KV Cache 容量 | 512512 tokens | 826240 tokens | +61.21% |
| 40960 长度理论并发 | 12.51x | 20.17x | +61.23% |

由于两边均设置 `gpu-memory-utilization=0.95`，W8A8 释放的权重显存会被 vLLM 用于更大的 KV Cache，因此 `npu-smi` 总占用接近是正常现象。

本文结果表明：W8A8 将模型权重占用降低 47.33%，并将 KV Cache 容量提升约 61%；但在本次并发 1、短输出的 TextVQA 负载下没有带来速度提升，请求吞吐下降 5.78%，平均 E2EL 增加 6.13%。该结果不代表饱和吞吐上限，本文仅将已验证收益归纳为权重显存与服务容量改善。

## 常见问题

### 为什么量化环境建议使用 venv？

量化依赖版本与部署环境可能不同。venv 可以隔离 Python 包，同时复用系统 Python、CANN 和 NPU 驱动。

### 为什么音频塔不量化？

官方配置排除 `*audio_tower*`，用于降低音频前端量化带来的精度风险。代价是音频塔部分不获得 INT8 显存和计算收益。

### 为什么 W8A8 服务必须使用量化目录？

AscendV1 量化加载需要读取量化权重和 `quant_model_description.json`。`--quantization ascend` 只指定加载方式，不能把 FP 权重临时变成 W8A8。

### 为什么两种服务的总显存占用接近？

vLLM 会按 `gpu-memory-utilization` 预留显存。权重变小后，更多显存被分配给 KV Cache。应比较启动输出中的权重显存和 KV Cache，而不是只看总保留显存。

### 音频或视频评测失败时如何排查？

优先确认数据位于 AISBench 内置任务要求的目录，并且 `--allowed-local-media-path` 覆盖 `${AISBENCH_PATH}/ais_bench/datasets`。Video-MME 和 `vocalsound_gen` 通过 `file://` URL 传递媒体，服务进程必须有权读取对应 MP4 或 WAV 文件。

## 参考资料

- [msModelSlim 量化快速入门](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/quick_start/quantization_quick_start/)
- [msModelSlim 一键量化指南](https://gitcode.com/Ascend/msmodelslim/blob/master/docs/zh/user_guide/feature_guide/quick_quantization_v1/usage.md)
- [Qwen3-Omni 量化示例](https://gitcode.com/Ascend/msmodelslim/tree/master/example/multimodal_vlm/Qwen3-Omni)
- [Qwen3-Omni-30B-A3B-Instruct Hugging Face](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- [Qwen3-Omni-30B-A3B-Instruct ModelScope](https://modelscope.cn/models/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- [vLLM Ascend Quick Start](https://docs.vllm.ai/projects/ascend/en/latest/quick_start.html)
- [vllm-ascend 官方镜像仓库](https://link.gitcode.com/?target=https%3A%2F%2Fquay.io%2Frepository%2Fascend%2Fvllm-ascend%3Ftab%3Dtags&from=https%3A%2F%2Fgitcode.com%2FAscend%2Fmsmodelslim%2Fblob%2Fmaster%2Fdocs%2Fzh%2Fquick_start%2Fquantization_quick_start.md&lang=zh&theme=white)
- [vLLM Ascend 使用 AISBench](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/evaluation/using_ais_bench.html)
- [AISBench](https://github.com/AISBench/benchmark)
- [AISBench Video-MME 配置](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/videomme/README.md)
- [AISBench VocalSound 配置](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/vocalsound/README.md)
- [AISBench TextVQA 配置](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/textvqa/README.md)
- [Video-MME Hugging Face](https://huggingface.co/datasets/lmms-lab/Video-MME)
- [Video-MME ModelScope](https://www.modelscope.cn/datasets/lmms-lab/Video-MME)
- [VocalSound Hugging Face](https://huggingface.co/datasets/maoxx241/audio_vocalsound_16k_subset)
- [TextVQA Hugging Face](https://huggingface.co/datasets/maoxx241/textvqa_subset)
