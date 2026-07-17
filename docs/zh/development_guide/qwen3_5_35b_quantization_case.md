# Qwen3.5-35B-A3B W8A8 多模态量化实践

## 概述

本文以 Qwen3.5-35B-A3B 为例，介绍如何在 4 张 Ascend 910B3 上完成 msModelSlim V1 一键 W8A8 量化、vLLM-Ascend 服务化部署、TextVQA 精度测试和性能测试。

### 案例目标

- 使用 msModelSlim V1 一键生成 Qwen3.5-35B-A3B W8A8 权重；
- 复现从环境配置、模型下载、量化到 vLLM-Ascend 服务化推理的完整流程；
- 在 TextVQA 上比较 BF16 与 W8A8 精度；
- 比较两种权重的内存、吞吐和时延，并给出部署建议及常见问题处理方法。

## 模型与量化方案

### 模型结构

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) 是带视觉编码器的因果语言模型，采用 Gated DeltaNet、门控注意力和稀疏 MoE 混合架构。

| 项目         | 配置                                                              |
| ------------ | ----------------------------------------------------------------- |
| 参数量       | 总参数 35B，每个 Token 激活约 3B                                  |
| 语言模型层数 | 40                                                                |
| 隐藏维度     | 2048                                                              |
| 层布局       | `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Gated Attention → MoE))` |
| MoE          | 256 个路由专家，每个 Token 激活 8 个路由专家和 1 个共享专家       |
| 原生上下文   | 262,144 Token                                                     |
| 输入         | 文本、单图或多图、视频                                            |
| 输出         | 文本，可用于视觉问答、OCR、文档理解和图文推理                     |

公开 TextVQA 中存在高分辨率图片，视觉分词后的单条输入可能超过 8K Token。本案例的精度与功能验证服务使用模型原生的 262,144 Token 上限；性能清单中最长已知输入为 15,585 Token，因此压力测试统一设置 `--max-model-len 16384`，避免 262K 上限带来与业务无关的调度和内存配置。两种测试均为每张卡固定 8 GB KV Cache。生产环境应先统计真实视觉 Token 分布，再设置上下文上限。

### 输入输出与典型场景

服务化接口使用 OpenAI 兼容的 `messages` 格式。单条用户消息可以同时包含 `text` 和一个或多个 `image_url`；图片既可以使用服务可访问的 URL，也可以使用 `data:image/...;base64,...`。模型输出为文本。本案例的 TextVQA 请求均为单图，因此服务启动参数将每个提示中的图片数量限制为 1。

| 场景           | 典型输入                   | 典型输出                     |
| -------------- | -------------------------- | ---------------------------- |
| 视觉问答       | 图片和自然语言问题         | 简短答案或解释               |
| OCR 与文档理解 | 包含文字、表格或版面的图片 | 文字识别、字段提取或文档问答 |
| 图表与图文推理 | 图表、示意图和问题         | 数值、关系判断或推理结论     |
| 多图或视频理解 | 多张图片或视频帧和文本指令 | 内容总结、事件描述或跨帧问答 |

### 为什么选择 W8A8

本案例使用动态 W8A8：权重采用按通道对称 INT8 MinMax 量化，激活采用按 Token 对称动态 INT8 MinMax 量化。选择该方案的原因如下：

- INT8 权重显著降低权重体积和加载后的 HBM 占用；
- 动态 per-token 激活量化对不同图片和问题引起的激活幅值变化更稳健；
- vLLM-Ascend 可直接加载 msModelSlim 导出的 AscendV1 权重；
- 相比更低位宽，W8A8 通常更容易满足多模态理解任务小于 1 个百分点的精度损失约束。

一键量化会匹配仓库内的 `lab_practice/qwen3_5_moe/qwen3_5_moe_w8a8.yaml` 最佳实践。该配置量化语言模型中的注意力线性层和 MoE 路由专家，同时保留以下精度敏感部分为浮点：

- 视觉编码器；
- 注意力输出投影 `o_proj`；
- MTP（Multi-Token Prediction）分支；
- 共享专家以及最佳实践未显式选中的其他层。

因此，“W8A8”表示模型主要计算层采用 W8A8，并不表示模型中的每一个参数都转换为 INT8。

## 实验环境

### 硬件与软件

| 项目        | 本案例配置                                                         |
| ----------- | ------------------------------------------------------------------ |
| 服务器      | Kunpeng 920，2 TiB 主机内存                                        |
| NPU         | 4 × Ascend 910B3，每卡 65,536 MB HBM                               |
| 操作系统    | Ubuntu 22.04.5 LTS，aarch64                                        |
| 驱动        | 25.2.0                                                             |
| CANN        | 9.0.0                                                              |
| Python      | 3.12.13                                                            |
| msModelSlim | 26.1.0，源码提交 `befee1356cfe56c07a71950b473d9c1485ac3d1a`        |
| 量化环境    | PyTorch 2.10.0+cpu、torch-npu 2.10.0、Transformers 5.2.0           |
| 推理环境    | vLLM 0.21.0、vLLM-Ascend 0.21.0rc1、Transformers 5.5.4             |
| 模型下载    | ModelScope 1.37.1                                                  |
| 评测工具    | AISBench Benchmark 提交 `7dc0ce231c63b596bdb1a2e8b987a887bb756f72` |
| 数据集      | AISBench TextVQA 公开转换集，4,984 题、引用 3,157 张图片           |

建议至少预留 180 GB 磁盘空间，用于同时存放浮点权重、量化权重、数据集、推理缓存和日志。量化过程在 CPU 上逐层加载权重并在 NPU 上执行量化，建议主机内存不少于 128 GB。

模型、图片、服务日志和性能结果应放在服务器本地高 IO 目录 `/workspace`；大文件和最终结果归档到共享存储 `/user_data`。

### 加载 CANN 环境

以下命令需要根据实际 CANN 安装路径调整：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:\
/usr/local/Ascend/driver/lib64/common:\
/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH}
npu-smi info
```

### 创建隔离环境

本次推理环境使用 vLLM 0.21.0 与 vLLM-Ascend 0.21.0rc1。若宿主机尚未准备推理环境，可按 [vLLM-Ascend 0.21.0rc 安装文档](https://docs.vllm.ai/projects/ascend/en/releases-v0.21.0rc/installation.html) 拉取 Atlas A2/Ascend 910B 对应镜像：

```bash
export IMAGE=quay.io/ascend/vllm-ascend:v0.21.0rc1
docker pull ${IMAGE}
docker run --rm -it \
  --name qwen35-vllm \
  --net=host --shm-size=1g \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /workspace:/workspace \
  ${IMAGE} bash
```

进入推理环境后核对实际加载版本，不要仅依据镜像标签判断：

```bash
python - <<'PY'
from importlib.metadata import version

for package in ("vllm", "vllm-ascend", "transformers", "torch", "torch-npu"):
    print(package, version(package))
PY
```

量化适配要求 `transformers==5.2.0`，而推理镜像已经集成 vLLM-Ascend 及其依赖。在推理环境内另建量化虚拟环境：

```bash
# 量化环境
python3 -m venv --system-site-packages /workspace/venvs/qwen35-quant
source /workspace/venvs/qwen35-quant/bin/activate
cd /workspace/msmodelslim
pip install -r requirements.txt
pip install modelscope==1.37.1 transformers==5.2.0 typer-slim
pip install --no-build-isolation .

# 检查量化入口与关键版本
source /usr/local/Ascend/cann-9.0.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
msmodelslim --help >/dev/null
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python - <<'PY'
import torch
import torch_npu
import transformers
print("torch:", torch.__version__)
print("torch_npu:", torch_npu.__version__)
print("transformers:", transformers.__version__)
print("NPU count:", torch.npu.device_count())
PY
```

**说明**：`--system-site-packages` 用于复用推理镜像中的 PyTorch 和 torch-npu，`pip check` 可能因此报告量化环境并不调用的 vLLM/Transformers 依赖冲突，不应把它作为量化入口的通过条件。若跳过运行时依赖安装，量化命令可能在导入阶段提示缺少 `pygtrie`、`easydict`、`wcmatch` 或 `accelerate`。安装完成后应先加载 CANN/ATB 环境，再执行 `msmodelslim --help` 和上述导入检查；否则 `torch_npu` 可能因找不到 `libhccl.so` 导致入口检查失败。量化结束后退出该虚拟环境，服务化推理使用镜像原有环境。

## 准备模型与 TextVQA

### 下载模型

本案例从 ModelScope 下载模型。请确认模型名称为 `Qwen3.5-35B-A3B`，不要误用名称相近的 Qwen3.6 权重。

```bash
export MODEL_PATH=/workspace/models/Qwen3.5-35B-A3B
TORCH_DEVICE_BACKEND_AUTOLOAD=0 modelscope download \
  --model Qwen/Qwen3.5-35B-A3B \
  --local_dir ${MODEL_PATH} \
  --max-workers 20
```

下载完成后记录模型来源信息和权重索引校验值：

```bash
strings ${MODEL_PATH}/.msc \
  | grep -A2 -F 'model.safetensors.index.json' \
  | tail -n 1 | tr -d '('
sha256sum ${MODEL_PATH}/model.safetensors.index.json
find ${MODEL_PATH} -maxdepth 1 -name '*.safetensors' -print0 \
  | sort -z | xargs -0 sha256sum > model_sha256.txt
```

本次实验下载的模型 revision 和索引文件 SHA256 如下：

```text
model.safetensors.index.json revision: 325f0eec2a7e4b4c79f83177c4576bae89e29996
model.safetensors.index.json sha256: d8d0b7ca4e61ae107e3e87a3ff21136b3ac7c789e64bb24267227ca804e04205
```

### 准备 TextVQA 公开转换集

AISBench 固定到本案例验证过的提交：

```bash
export BENCHMARK_PATH=/workspace/benchmark
git clone https://github.com/AISBench/benchmark.git ${BENCHMARK_PATH}
cd ${BENCHMARK_PATH}
git checkout 7dc0ce231c63b596bdb1a2e8b987a887bb756f72
python3 -m venv --system-site-packages /workspace/venvs/aisbench
source /workspace/venvs/aisbench/bin/activate
pip install -r requirements/runtime.txt
pip install huggingface_hub==1.19.0
export PYTHONPATH=${PWD}
export TORCH_DEVICE_BACKEND_AUTOLOAD=0  # 评测客户端不使用 NPU
```

下载本案例使用的 TextVQA 转换集，并放入 benchmark 根目录下的 `data/textvqa`：

```bash
hf download maoxx241/textvqa_subset \
  --repo-type dataset \
  --local_dir data/textvqa
```

该数据用于 [AISBench TextVQA 配置](https://github.com/AISBench/benchmark/tree/7dc0ce231c63b596bdb1a2e8b987a887bb756f72/ais_bench/benchmark/configs/datasets/textvqa)。下载完成后，把评测 JSON 链接到内置配置所期望的位置：

```bash
mkdir -p ais_bench/datasets/textvqa/textvqa_json
ln -sfn "${PWD}/data/textvqa/textvqa_val.jsonl" \
  ais_bench/datasets/textvqa/textvqa_json/textvqa_val.jsonl
ln -sfn "${PWD}/data/textvqa/textvqa_val_annotations.json" \
  ais_bench/datasets/textvqa/textvqa_json/textvqa_val_annotations.json
```

随后检查公开转换文件的题目数、引用图片数和文件完整性：

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("data/textvqa")
rows = [json.loads(line) for line in
        (root / "textvqa_val.jsonl").read_text().splitlines()]
image_paths = {Path(row["image"]) for row in rows}
missing = [path for path in image_paths if not path.is_file()]
print("questions:", len(rows))
print("referenced images:", len(image_paths))
print("missing images:", len(missing))
PY
sha256sum data/textvqa/textvqa_val.jsonl \
  data/textvqa/textvqa_val_annotations.json
```

期望输出为：

```text
questions: 4984
referenced images: 3157
missing images: 0
05689c2519aaf0ec430a981ec83a6c9675728db886a71f3ee8c6ebf29bae3e7f  textvqa_val.jsonl
f27f694a3f2469abfd3af093b7da1ab9c176625c1a8cb50542bc3b9f7706946f  textvqa_val_annotations.json
```

本案例不改写 `textvqa_val.jsonl`，精度分母固定为其中的 4,984 题。数据包还包含原始 TextVQA 标注，题目数可能与该转换文件不同；复现实验时应以该转换文件及其 SHA256 为准。若下载后的 SHA256 与上述值不一致，说明数据集 revision 或文件内容已变化，不应采用该轮精度结果。图片路径必须指向当前机器上的 `train_images` 目录。

## 一键 W8A8 量化

本案例直接使用仓库最佳实践中配置的 `lab_calib/calibImages`，其中包含 2 张 COCO 图片，默认提示词为 `Describe this image in detail.`。动态激活量化在推理时按 Token 计算量化参数；校准图片仍用于驱动多模态模型前向和量化流程。复现时不要在未记录的情况下替换该目录内容。

退出 msModelSlim 源码目录后执行量化，避免当前目录中的同名包影响已安装版本：

```bash
source /workspace/venvs/qwen35-quant/bin/activate
source /usr/local/Ascend/cann-9.0.0/set_env.sh

export MODEL_PATH=/workspace/models/Qwen3.5-35B-A3B
export QUANT_PATH=/workspace/models/Qwen3.5-35B-A3B-W8A8
export ASCEND_RT_VISIBLE_DEVICES=0
export NPU_BUS_ID=0000:C1:00.0  # 从 npu-smi info 获取并按当前机器修改

cd /workspace
START_TIME=$(date +%s)
set -o pipefail
(
  echo timestamp,hbm_used_mb
  while true; do
    HBM_USED=$(npu-smi info 2>/dev/null | awk -v bus="${NPU_BUS_ID}" \
      '$0 ~ bus {print $(NF-3); exit}')
    if [[ ${HBM_USED} =~ ^[0-9]+$ ]]; then
      echo "$(date --iso-8601=seconds),${HBM_USED}"
    fi
    sleep 2
  done
) > qwen35_quant_hbm.csv &
MONITOR_PID=$!
trap 'kill ${MONITOR_PID} 2>/dev/null || true' EXIT
/usr/bin/time -v -o qwen35_quant_time.txt msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${QUANT_PATH} \
  --device npu \
  --model_type Qwen3.5-35B-A3B \
  --quant_type w8a8 \
  --trust_remote_code True 2>&1 | tee qwen35_quant.log
QUANT_STATUS=${PIPESTATUS[0]}
kill ${MONITOR_PID} 2>/dev/null || true
wait ${MONITOR_PID} 2>/dev/null || true
trap - EXIT
echo "elapsed_seconds=$(( $(date +%s) - START_TIME ))"
if (( QUANT_STATUS != 0 )); then
  exit ${QUANT_STATUS}
fi
grep -q 'QUANTIZATION: END' qwen35_quant.log
```

**注意**：`--trust_remote_code True` 可能执行模型目录中的自定义代码，只应对来源和校验值均可信的模型权重启用。

量化完成后检查 AscendV1 描述文件、分片数量和目录大小：

```bash
test -f ${QUANT_PATH}/quant_model_description.json
python - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path

description = json.loads(
    (Path(os.environ["QUANT_PATH"]) /
     "quant_model_description.json").read_text()
)
layer_types = {"W8A8_DYNAMIC", "FLOAT"}
quant_types = Counter(value for value in description.values()
                      if isinstance(value, str) and value in layer_types)
metadata = {key: value for key, value in description.items()
            if not (isinstance(value, str) and value in layer_types)}
print("description entries:", len(description))
print("quant types:", quant_types)
print("metadata entries:", len(metadata))
print("metadata value types:", Counter(type(value).__name__
                                       for value in metadata.values()))
for name, pattern in {
    "visual": "model.visual",
    "o_proj": ".self_attn.o_proj.",
    "mtp": "mtp",
}.items():
    values = [value for key, value in description.items()
              if pattern in key.lower() and isinstance(value, str)]
    print(name, Counter(values))
PY
find ${QUANT_PATH} -maxdepth 1 -name '*.safetensors' -printf '%f %s\n' | sort
du -sh ${MODEL_PATH} ${QUANT_PATH}
```

本次量化耗时 22 分 01 秒（1,321 秒），主机峰值 RSS 为 62.21 GiB。量化期间 NPU 0 的峰值 HBM 为 6.49 GiB；扣除量化前 3.32 GiB 的设备基线后，增量为 3.17 GiB。量化目录包含 10 个 safetensors 分片，共 37.08 GiB，相比 66.99 GiB 的浮点模型目录减少 44.65%。描述文件包含 93,956 个条目，其中层量化条目为 93,952 个：92,251 个为 `W8A8_DYNAMIC`、1,701 个为 `FLOAT`；另有 4 个元数据条目（1 个字符串版本号、2 个字典值和 1 个整数值）。视觉编码器的 333 个条目、`o_proj` 的 11 个条目和 MTP 的 785 个条目均为 `FLOAT`，与最佳实践的量化范围一致。

**说明**：量化时间使用开始和结束时间戳统计，主机峰值 RSS 取自 `/usr/bin/time -v`，NPU HBM 每 2 秒采样一次。HBM 增量用于排除设备上常驻进程的基线占用。

量化结果摘要如下。复现时应同时保存 `qwen35_quant.log`、`qwen35_quant_time.txt`、`qwen35_quant_hbm.csv`、描述文件统计输出和 `du -sh` 输出，作为耗时、RSS/HBM、分片数量与目录体积的原始证据：

| 指标                       |               实测结果 | 口径                                       |
| -------------------------- | ---------------------: | ------------------------------------------ |
| 量化耗时                   |               1,321 秒 | 从量化命令开始到正常退出的墙钟时间         |
| 主机峰值 RSS               |              62.21 GiB | `/usr/bin/time -v` 的最大常驻集            |
| NPU HBM 基线 / 峰值 / 增量 | 3.32 / 6.49 / 3.17 GiB | NPU 0，每 2 秒采样                         |
| BF16 / W8A8 权重目录       |      66.99 / 37.08 GiB | W8A8 减少 44.65%                           |
| W8A8 safetensors 分片      |                  10 个 | 量化目录顶层文件                           |
| 层量化条目                 |              93,952 个 | 92,251 个 `W8A8_DYNAMIC`，1,701 个 `FLOAT` |
| 描述文件元数据             |                   4 个 | 1 个字符串、2 个字典、1 个整数             |

## 使用 vLLM-Ascend 部署

以下命令必须在 vLLM-Ascend 推理环境中执行，不能继续使用 Transformers 5.2.0 的量化虚拟环境。新建终端或退出量化环境后，统一设置模型、数据集和运行时路径：

```bash
if [[ -n ${VIRTUAL_ENV:-} ]]; then deactivate; fi
source /usr/local/Ascend/cann-9.0.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export MODEL_PATH=/workspace/models/Qwen3.5-35B-A3B
export QUANT_PATH=/workspace/models/Qwen3.5-35B-A3B-W8A8
export BENCHMARK_PATH=/workspace/benchmark
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
```

### 启动 BF16 精度/功能服务

以下 TP4 配置用于全量精度和功能验证。性能测试使用后文的 DP2×TP2/DP4×TP1 优化配置，不应把两类结果混用。

```bash
vllm serve ${MODEL_PATH} \
  --served-model-name qwen3.5-35b \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --tensor-parallel-size 4 \
  --max-model-len 262144 \
  --max-num-seqs 16 \
  --kv-cache-memory-bytes 8G \
  --limit-mm-per-prompt '{"image": 1}' \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --trust-remote-code
```

### 启动 W8A8 精度/功能服务

先停止 BF16 服务并确认 8000 端口已释放。W8A8 服务除量化参数和模型路径外，其余参数必须与 BF16 一致：

```bash
vllm serve ${QUANT_PATH} \
  --served-model-name qwen3.5-35b \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --quantization ascend \
  --tensor-parallel-size 4 \
  --max-model-len 262144 \
  --max-num-seqs 16 \
  --kv-cache-memory-bytes 8G \
  --limit-mm-per-prompt '{"image": 1}' \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --trust-remote-code
```

### 验证图文请求

健康检查和模型列表：

```bash
curl -f http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models | python -m json.tool
```

将测试图片编码为 Base64 并发送 OpenAI 兼容请求：

```bash
IMAGE_B64=$(base64 -w 0 \
  ${BENCHMARK_PATH}/data/textvqa/train_images/003a8ae2ef43b901.jpg)
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"qwen3.5-35b\",
    \"temperature\": 0,
    \"max_tokens\": 32,
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/jpeg;base64,${IMAGE_B64}\"}},
        {\"type\": \"text\", \"text\": \"What is the brand of this camera? Answer using a single word or phrase.\"}
      ]
    }]
  }" | python -m json.tool
```

正常情况下，BF16 和 W8A8 服务应均返回 HTTP 200，并成功识别图片中的相机品牌。

## TextVQA 精度验证

### 评测口径

本案例使用公开 `textvqa_val.jsonl` 的全部 4,984 题，不抽样。提示词为：

```text
{question} Answer the question using a single word or phrase.
```

生成参数固定为 `temperature=0`、`max_tokens=32`、`enable_thinking=false`。AISBench 的 `TEXTEvaluator` 按官方 VQA consensus 规则处理大小写、标点、冠词和数字，并对每个问题的 10 个人工答案计算一致性准确率。

### 执行评测

在 `ais_bench/benchmark/configs/models/vllm_api` 下新建 `qwen35_vllm_accuracy.py`。该文件不修改 AISBench 内置的通用配置，便于固定并复查本案例参数：

```python
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.postprocess.model_postprocessors import (
    extract_non_reasoning_content,
)

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="qwen35-vllm-accuracy",
        path="",
        model="qwen3.5-35b",
        stream=False,
        request_rate=0,
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip="localhost",
        host_port=8000,
        url="",
        max_out_len=32,
        batch_size=8,
        trust_remote_code=False,
        generation_kwargs=dict(temperature=0.0, ignore_eos=False),
        pred_postprocessor=dict(type=extract_non_reasoning_content),
    )
]
```

分别启动 BF16 和 W8A8 服务，并在健康检查通过后执行相同命令。`-w` 指定独立输出目录，避免两种权重的结果互相覆盖：

```bash
cd ${BENCHMARK_PATH:-/workspace/benchmark}
export PYTHONPATH=${PWD}
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m ais_bench.benchmark.cli.main \
  --models qwen35_vllm_accuracy \
  --datasets textvqa_gen_base64 \
  --mode all \
  -w outputs/qwen35_bf16_accuracy
```

评测 W8A8 时仅把输出目录改为 `outputs/qwen35_w8a8_accuracy`，模型配置、数据集配置和服务参数均保持不变。

检查推理进度、失败请求数和最终结果：

```bash
set -euo pipefail
for WEIGHT in bf16 w8a8; do
  ROOT=outputs/qwen35_${WEIGHT}_accuracy
  RUN_DIR=$(find "${ROOT}" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)
  PREDICTION=$(find "${RUN_DIR}/predictions" -type f -name textvqa.jsonl)
  RESULT=$(find "${RUN_DIR}/results" -type f -name textvqa.json)
  SUMMARY=$(find "${RUN_DIR}/summary" -type f -name '*.csv')

  echo "===== ${WEIGHT^^} ====="
  printf 'completed_requests: '
  wc -l < "${PREDICTION}"
  if grep -RE 'FAIL[^0-9]*[1-9][0-9]*' "${RUN_DIR}/logs/infer"; then
    echo 'nonzero failure count found'
    exit 1
  else
    echo 'failed_requests: 0'
  fi
  cat "${RESULT}"
  cat "${SUMMARY}"
done
```

本次完整评测终端输出中的关键内容为：

```text
===== BF16 =====
completed_requests: 4984
failed_requests: 0
{"accuracy": 82.32343499197474}
===== W8A8 =====
completed_requests: 4984
failed_requests: 0
{"accuracy": 82.18900481540973}
```

### 精度结果

| 权重 |    完成请求 | 失败请求 | TextVQA accuracy | 相对 BF16 绝对百分点差值 |
| ---- | ----------: | -------: | ---------------: | -----------------------: |
| BF16 | 4,984/4,984 |        0 |           82.32% |                        - |
| W8A8 | 4,984/4,984 |        0 |           82.19% |           -0.13 个百分点 |

精度差值按 `W8A8 accuracy - BF16 accuracy` 计算。使用未四舍五入的结果计算得到 -0.1344 个百分点，绝对值为 0.1344 个百分点，小于 1.00 个百分点；按 BF16 精度归一化后的相对降幅为 0.1633%，同样小于 1%。默认 V1 最佳实践已达到精度门槛，因此本案例不再进行敏感层回退。原始 summary CSV 位于 `outputs/qwen35_bf16_accuracy/*/summary/*.csv` 和 `outputs/qwen35_w8a8_accuracy/*/summary/*.csv`，评测结果汇总图如下：

![TextVQA 公开转换集精度](../../assets/qwen3_5_35b_quantization_case/textvqa_accuracy.png)

## 性能验证

### 测试方法

本节继续使用 TextVQA，而不是随机纯文本。为了让重复压力测试既覆盖图像尺寸分布，又避免同一图片重复改变缓存命中率，从 3,157 张被引用的唯一图片中固定选择 256 张：先按像素面积和 `question_id` 排序，再等距覆盖完整分位区间，最后用 bit-reversal 顺序交错大、小图片。样本像素面积最小值、中位数、最大值分别为 262,144、781,312 和 15,925,248。

JSONL 中的 `image_files` 是当前机器的绝对路径，因此直接计算整个文件的 SHA256 会随部署目录变化。本文改为对有序样本的 `question_id`、图片文件名、提示词、宽、高和像素面积做规范化序列化，得到与路径无关的清单 SHA256：

```text
a018c8de594e153b7b50a5a95905d5cdf6ecf27448110311bdb647ac3177fc19
```

下面的核心代码可复现清单。`image_files` 必须指向服务可访问的本地图片：

```python
import json
import hashlib
import statistics
from pathlib import Path
from PIL import Image

root = Path("/workspace/benchmark/data/textvqa")
output = Path("/workspace/results/textvqa_perf_256.jsonl")
rows = [json.loads(line) for line in
        (root / "textvqa_val.jsonl").read_text().splitlines()]
unique = {}
for row in rows:
    unique.setdefault(row["image"], row)

ranked = []
for row in unique.values():
    image = root / "train_images" / Path(row["image"]).name
    with Image.open(image) as handle:
        width, height = handle.size
    ranked.append((width * height, int(row["question_id"]),
                   width, height, row, image))
ranked.sort(key=lambda item: (item[0], item[1]))

indices = [round(i * (len(ranked) - 1) / 255) for i in range(256)]
selected = [ranked[index] for index in indices]
order = [int(f"{i:08b}"[::-1], 2) for i in range(256)]
selected = [selected[index] for index in order[1:] + order[:1]]

output.parent.mkdir(parents=True, exist_ok=True)
digest = hashlib.sha256()
areas = []
with output.open("w") as stream:
    for area, question_id, width, height, row, image in selected:
        prompt = (row["question"] +
                  " Answer the question using a single word or phrase.")
        record = {
            "prompt": prompt,
            "image_files": [str(image.resolve())],
            "question_id": question_id,
            "width": width,
            "height": height,
            "pixel_area": area,
        }
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        canonical = {
            "question_id": question_id,
            "image": image.name,
            "prompt": prompt,
            "width": width,
            "height": height,
            "pixel_area": area,
        }
        digest.update((json.dumps(canonical, ensure_ascii=False,
                                  sort_keys=True, separators=(",", ":")) +
                       "\n").encode())
        areas.append(area)

print("samples:", len(selected))
print("pixel area min/median/max:",
      min(areas), int(statistics.median(areas)), max(areas))
print("canonical sha256:", digest.hexdigest())
```

测试分为两个负载：

| 负载     | 请求数 | 唯一图片 | 并发 |  固定输出 | 用途                           |
| -------- | -----: | -------: | ---: | --------: | ------------------------------ |
| C1 延迟  |     64 |       64 |    1 |  64 Token | TTFT、TPOT、E2E 和单流生成吞吐 |
| C64 吞吐 |    256 |      256 |   64 | 128 Token | 整机请求吞吐与输出 Token 吞吐  |

两种负载均设置 `temperature=0`、`ignore_eos=true`、`enable_thinking=false`，禁用清单乱序。每个服务先执行一次完整 C64 校准，再执行 3 轮 C1 和 3 轮 C64 正式测试；每个命令内部另发送 16 个 warm-up 请求。表格报告 3 轮算术平均，并给出吞吐最小值—最大值。三种配置的正式请求均为 960/960 成功。

### 性能服务配置

性能服务参考 vLLM-Ascend 0.21.0rc 的[同类 Qwen3.5-style 混合架构样例](https://docs.vllm.ai/projects/ascend/en/releases-v0.21.0rc/tutorials/models/Qwen3.6-35B-A3B.html)，采用异步调度、MTP、完整解码图、CPU 绑核、FlashComm 和共享专家重叠。MM processor cache 和 prefix cache 均关闭，以避免前一轮图片缓存改变后一轮结果；API access log 关闭。

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_USE_V1=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_TORCH_PROFILER_WITH_STACK=0
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export OMP_NUM_THREADS=1
export OMP_PROC_BIND=false

COMMON_ARGS=(
  --served-model-name qwen3.5-35b
  --host 127.0.0.1 --port 8000
  --disable-uvicorn-access-log --no-enable-log-requests
  --dtype bfloat16 --safetensors-load-strategy prefetch
  --seed 1024
  --max-model-len 16384 --max-num-batched-tokens 16384
  --kv-cache-memory-bytes 8G --no-enable-prefix-caching
  --mm-processor-cache-gb 0
  --limit-mm-per-prompt '{"image": 1}'
  --allowed-local-media-path /workspace/benchmark/data/textvqa/train_images
  --reasoning-parser qwen3
  --default-chat-template-kwargs '{"enable_thinking": false}'
  --async-scheduling
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}'
  --trust-remote-code
)
```

BF16 DP2×TP2：

```bash
vllm serve ${MODEL_PATH} "${COMMON_ARGS[@]}" \
  --data-parallel-size 2 --tensor-parallel-size 2 \
  --enable-expert-parallel --max-num-seqs 32 \
  --compilation-config \
    '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,16,32,64,128]}' \
  --additional-config \
    '{"enable_cpu_binding":true,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true}'
```

W8A8 DP2×TP2 仅更换模型、增加量化参数，其余配置与 BF16 一致：

```bash
vllm serve ${QUANT_PATH} "${COMMON_ARGS[@]}" \
  --quantization ascend \
  --data-parallel-size 2 --tensor-parallel-size 2 \
  --enable-expert-parallel --max-num-seqs 32 \
  --compilation-config \
    '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,16,32,64,128]}' \
  --additional-config \
    '{"enable_cpu_binding":true,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true}'
```

W8A8 DP4×TP1 在每张卡上放置一个副本，用于测试量化后的部署拓扑收益。FlashComm 只支持 `tp_size > 1`，TP1 配置不能开启：

```bash
vllm serve ${QUANT_PATH} "${COMMON_ARGS[@]}" \
  --quantization ascend \
  --data-parallel-size 4 --tensor-parallel-size 1 \
  --max-num-seqs 16 \
  --compilation-config \
    '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64]}' \
  --additional-config '{"enable_cpu_binding":true}'
```

### 资源采样

每次只启动一个服务。启动服务前记录 4 卡 HBM 基线，其中 `KIND` 分别取 `bf16_dp2_tp2`、`w8a8_dp2_tp2` 和 `w8a8_dp4_tp1`：

```bash
KIND=bf16_dp2_tp2
mkdir -p /workspace/results/resources
HBM_BASELINE=$(npu-smi info 2>/dev/null \
  | sed -n 's/.*[[:space:]]\([0-9][0-9]*\)[[:space:]]*\/[[:space:]]*65536.*/\1/p' \
  | head -4 | awk '{sum += $1} END {print sum + 0}')
printf 'timestamp=%s\nhbm_sum_mb=%s\n' \
  "$(date --iso-8601=seconds)" "${HBM_BASELINE}" \
  > /workspace/results/resources/baseline_${KIND}.txt
```

服务启动后，在另一终端找到 vLLM 启动进程及其会话，并每秒采样 4 卡 HBM 合计和该服务会话的 RSS 合计。正式测试目录中的 `started_at.txt`、`finished_at.txt` 用于截取统计窗口：

```bash
KIND=bf16_dp2_tp2
SERVICE_PID=$(pgrep -fo 'vllm serve .*Qwen3.5-35B-A3B')
SERVICE_SID=$(ps -o sid= -p "${SERVICE_PID}" | tr -d ' ')
OUT=/workspace/results/resources/service_${KIND}.csv
echo timestamp,hbm_sum_mb,rss_sum_kb > "${OUT}"

while kill -0 "${SERVICE_PID}" 2>/dev/null; do
  HBM=$(npu-smi info 2>/dev/null \
    | sed -n 's/.*[[:space:]]\([0-9][0-9]*\)[[:space:]]*\/[[:space:]]*65536.*/\1/p' \
    | head -4 | awk '{sum += $1} END {print sum + 0}')
  RSS=$(ps -eo sid=,rss= \
    | awk -v sid="${SERVICE_SID}" '$1 == sid {sum += $2} END {print sum + 0}')
  printf '%s,%s,%s\n' "$(date --iso-8601=seconds)" "${HBM}" "${RSS}" \
    >> "${OUT}"
  sleep 1
done
```

### 执行基准

使用 vLLM 自带的服务基准工具保存汇总、每请求明细和统计窗口时间。为每个服务设置对应的 `KIND` 后，先执行一次不计入结果的完整 C64 校准，再交错执行 3 轮 C1 和 C64 正式测试：

```bash
set -euo pipefail
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
KIND=bf16_dp2_tp2  # 或 w8a8_dp2_tp2、w8a8_dp4_tp1

run_bench() {
  local PROFILE=$1 CONCURRENCY=$2 NUM_PROMPTS=$3 OUTPUT_LEN=$4 ROUND=$5
  local OUT=/workspace/results/outputs/${KIND}/${PROFILE}/c${CONCURRENCY}_r${ROUND}
  mkdir -p "${OUT}"
  date --iso-8601=seconds > "${OUT}/started_at.txt"
  vllm bench serve \
    --backend openai-chat \
    --base-url http://127.0.0.1:8000 \
    --endpoint /v1/chat/completions \
    --model "${MODEL_PATH}" --tokenizer "${MODEL_PATH}" \
    --served-model-name qwen3.5-35b \
    --dataset-name custom_mm \
    --dataset-path /workspace/results/textvqa_perf_256.jsonl \
    --custom-output-len "${OUTPUT_LEN}" \
    --disable-shuffle --num-prompts "${NUM_PROMPTS}" --num-warmups 16 \
    --request-rate inf --max-concurrency "${CONCURRENCY}" \
    --ignore-eos --temperature 0 \
    --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,99 \
    --seed 20260716 --save-result --save-detailed \
    --metadata kind="${KIND}" profile="${PROFILE}" \
      concurrency="${CONCURRENCY}" round="${ROUND}" \
    --result-dir "${OUT}" --result-filename result.json \
    2>&1 | tee "${OUT}/benchmark.log"
  date --iso-8601=seconds > "${OUT}/finished_at.txt"
}

run_bench calibration 64 256 128 0
sleep 10  # 为服务空载资源统计保留 10 个采样点
for ROUND in 1 2 3; do
  run_bench latency 1 64 64 "${ROUND}"
  run_bench throughput 64 256 128 "${ROUND}"
done

python - "${KIND}" <<'PY'
import json
import sys
from pathlib import Path

kind = sys.argv[1]
root = Path("/workspace/results/outputs") / kind
expected = {"latency": (64, 64), "throughput": (256, 128)}
files = []
for profile, (requests, output_len) in expected.items():
    for path in sorted((root / profile).glob("c*_r[1-3]/result.json")):
        result = json.loads(path.read_text())
        assert result["completed"] == requests, (path, result["completed"])
        assert result["failed"] == 0, (path, result["failed"])
        assert all(length == output_len for length in result["output_lens"]), path
        print(path, "completed=", result["completed"],
              "failed=", result["failed"],
              "output_throughput=", result["output_throughput"])
        files.append(path)
assert len(files) == 6, f"expected 6 formal results, got {len(files)}"
PY
```

结果分析前必须检查 `Successful requests`、`Failed requests`、数据清单 SHA256 和服务日志中的抢占/异常。

### 相同拓扑：量化本身的影响

| 配置           | C64 输出吞吐（token/s） | C64 请求吞吐（req/s） | C1 输出吞吐（token/s） | C1 p50 TTFT（ms） | C1 p50 TPOT（ms） | C1 p50 E2E（ms） |
| -------------- | ----------------------: | --------------------: | ---------------------: | ----------------: | ----------------: | ---------------: |
| BF16 DP2×TP2   | 402.65（355.18–428.70） |                3.1457 |                  31.40 |            731.62 |             20.17 |         2,010.14 |
| W8A8 DP2×TP2   | 371.25（328.61–406.19） |                2.9004 |                  30.99 |            749.04 |             20.66 |         2,046.09 |
| W8A8 相对 BF16 |          **降低 7.80%** |        **降低 7.80%** |         **降低 1.33%** |    **增加 2.38%** |    **增加 2.41%** |   **增加 1.79%** |

同一拓扑下，W8A8 节省 HBM，但没有获得速度收益。

### 部署拓扑：W8A8 DP4×TP1

| 配置           | C64 输出吞吐（token/s） | C64 请求吞吐（req/s） | C1 输出吞吐（token/s） | C1 p50 TTFT（ms） | C1 p50 TPOT（ms） | C1 p50 E2E（ms） |
| -------------- | ----------------------: | --------------------: | ---------------------: | ----------------: | ----------------: | ---------------: |
| BF16 DP2×TP2   | 402.65（355.18–428.70） |                3.1457 |                  31.40 |            731.62 |             20.17 |         2,010.14 |
| W8A8 DP4×TP1   | 379.33（368.14–393.70） |                2.9635 |                  38.97 |            504.77 |             17.52 |         1,616.04 |
| W8A8 相对 BF16 |          **降低 5.79%** |        **降低 5.79%** |        **提升 24.08%** |   **下降 31.01%** |   **下降 13.15%** |  **下降 19.61%** |

DP4×TP1 消除了单请求的 TP 通信，因此 C1 首 Token、逐 Token 和端到端时延均明显改善，单流输出吞吐提升 24.08%。但在 C64 下，每张卡执行完整 TP1 模型，整机输出吞吐仍比 BF16 DP2×TP2 低 5.79%。

三组 C1 的 p90 平均值如下，用于检查尾部延迟：

| 配置         | p90 TTFT（ms） | p90 TPOT（ms） | p90 E2E（ms） |
| ------------ | -------------: | -------------: | ------------: |
| BF16 DP2×TP2 |         783.63 |          23.96 |      2,234.23 |
| W8A8 DP2×TP2 |         815.50 |          23.18 |      2,229.20 |
| W8A8 DP4×TP1 |         542.28 |          20.44 |      1,791.90 |

### 权重、HBM 与主机内存

HBM 为 4 张卡合计使用量，并扣除服务启动前约 13.33 GiB 的设备基线。空载值取首个正式测试窗口前连续 10 个采样点的中位数，峰值取全部正式测试窗口内的最大值；采样周期为 1 秒。RSS 为同一 vLLM 服务会话内所有相关进程的合计值。

| 配置         |    磁盘体积 |    空载 HBM |    峰值 HBM |     空载 RSS |     峰值 RSS |
| ------------ | ----------: | ----------: | ----------: | -----------: | -----------: |
| BF16 DP2×TP2 |   66.99 GiB |  115.09 GiB |  131.06 GiB |    27.10 GiB |    35.51 GiB |
| W8A8 DP2×TP2 |   37.08 GiB |   99.92 GiB |  100.20 GiB |    62.38 GiB |    67.38 GiB |
| 相对 BF16    | 减少 44.65% | 减少 13.18% | 减少 23.55% | 增加 130.15% |  增加 89.75% |
| W8A8 DP4×TP1 |   37.08 GiB |  115.25 GiB |  115.26 GiB |    72.04 GiB |    78.91 GiB |
| 相对 BF16    | 减少 44.65% |  增加 0.14% | 减少 12.05% | 增加 165.81% | 增加 122.23% |

同拓扑 W8A8 的峰值 HBM 减少 23.55%。DP4×TP1 在四张卡上放置四份权重，空载 HBM 因而与 BF16 接近，但峰值仍减少 12.05%。

关键性能与资源摘要如下：

![BF16 与 W8A8 性能及资源对比](../../assets/qwen3_5_35b_quantization_case/performance_comparison.png)

## 结论与部署建议

- 默认 msModelSlim V1 W8A8 最佳实践在完整 4,984 题公开 TextVQA 转换集上取得 82.19%，相对 BF16 的 82.32% 下降 0.1344 个绝对百分点，满足小于 1.00 个百分点的精度要求；
- 相同 DP2×TP2 拓扑下，W8A8 将权重目录减少 44.65%、服务峰值 HBM 减少 23.55%，但 C64 输出吞吐降低 7.80%，C1 E2E 增加 1.79%。若目标只是降低 HBM，可以采用该拓扑；
- W8A8 DP4×TP1 的 C1 输出吞吐提升 24.08%，TTFT、TPOT、E2E 分别下降 31.01%、13.15%、19.61%，适合低并发、时延敏感或需要 4 个独立副本的服务；但 C64 整机输出吞吐仍降低 5.79%，高并发吞吐优先时本次结果仍支持 BF16 DP2×TP2；
- DP4×TP1 会在四卡保存四份量化权重，空载 HBM 与 BF16 接近；两种 W8A8 拓扑的主机 RSS 均明显高于 BF16，需要同时评估 NPU HBM 和主机内存；
- 在线服务应根据图片分辨率和实际提示长度逐步调高 `max-num-seqs`，不要直接照搬压力测试并发数；
- TextVQA 等短答案场景可以关闭思考输出，长链路视觉推理则应单独验证关闭思考后的能力变化；
- 生产环境应固定模型 revision、msModelSlim、CANN、vLLM-Ascend 和评测工具版本，并保存量化日志与校验值；
- 若更换驱动、CANN、推理框架版本或服务参数，应重新执行精度和性能回归。

## FAQ

### Transformers 版本冲突

**现象**：量化加载模型时报未知 `qwen3_5_moe`、类签名不匹配或依赖检查失败。

**处理**：量化环境固定 `transformers==5.2.0`。推理环境与 vLLM-Ascend 镜像配套，不要在推理环境中直接降级 Transformers。使用两个虚拟环境隔离依赖。

### 未加载 CANN 环境

**现象**：导入 `torch_npu` 时提示找不到 `libhccl.so`、`libascendcl.so`。

**处理**：先执行 CANN 和 ATB 的 `set_env.sh`，并确认驱动 `lib64` 已加入 `LD_LIBRARY_PATH`。然后运行 `npu-smi info` 和 `python -c "import torch_npu"` 验证。

### 量化或服务启动时 HBM 不足

**处理**：确认没有残留 NPU 进程；服务侧先降低 `--max-model-len`、`--max-num-seqs` 或 `--kv-cache-memory-bytes`；使用自动 KV Cache 分配时可降低 `--gpu-memory-utilization`。本案例精度服务使用模型原生 262K 上下文，性能服务按最长已知输入设置为 16K。固定 8 GB KV Cache 不能同时承载多个 262K 请求，应按业务输入长度和并发重新测算。

### 模型路径或模型版本错误

**现象**：`config.json` 架构不匹配，或日志中出现 Qwen3.6 模型名。

**处理**：检查 `${MODEL_PATH}/config.json` 中的 `model_type` 和 `architectures`，并核对 `.msc`、revision 与索引校验值。Qwen3.5 与 Qwen3.6 权重不能混用。

### Base64 请求失败

**现象**：服务返回图片无法解析、请求体过大或路径不可访问。

**处理**：Base64 URL 必须使用 `data:image/jpeg;base64,` 前缀；Linux 使用 `base64 -w 0` 去掉换行；不要把本地文件路径直接发送给远端服务。图片数量也不能超过 `--limit-mm-per-prompt`。

### DP4×TP1 启动时报 FlashComm 断言

**现象**：日志提示 `Flash Comm v1 is only supported when tp_size > 1`。

**处理**：FlashComm 用于 TP 通信，只能在 TP2 及以上开启。DP4×TP1 不需要 TP 通信，应从 `--additional-config` 中移除 `enable_flashcomm1`；DP2×TP2 可继续使用。两种配置不要共用同一份 additional config。

### 如何选择 DP2×TP2 或 DP4×TP1

- HBM 容量优先、希望保持与 BF16 相同并行方式：选择 W8A8 DP2×TP2；
- C1 时延或独立副本数优先：可以选择 W8A8 DP4×TP1；
- C64 整机吞吐优先：本次软件栈下 BF16 DP2×TP2 更快；
- 更换 CANN、vLLM-Ascend、MTP 或并发后，以上结论必须重新测量。

### TextVQA 精度损失达到或超过 1 个百分点

先确认 BF16/W8A8 使用同一 4,984 题清单、提示词、图片、生成参数和评测器，并检查失败请求。若口径一致仍不达标，可依次尝试：

1. 仅量化 MoE 路由专家层；
2. 将敏感专家的 `down_proj` 回退为浮点；
3. 使用敏感层分析或自动调优确定最小回退集合。

每次调优后都要重新进行完整精度测试和性能测试，采用第一个满足精度门槛且仍有性能收益的配置。

### vLLM-Ascend 无法加载量化权重

**处理**：确认量化目录包含 `quant_model_description.json` 和完整 safetensors 分片，启动参数包含 `--quantization ascend`，并使用与 AscendV1 格式兼容的 vLLM-Ascend 版本。若日志提示缺少某个分片，应重新检查量化导出是否正常结束以及磁盘空间是否充足。

## 参考资料

- [Qwen3.5-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- [Qwen3.5 官方 vLLM 推理配方](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html)
- [msModelSlim V1 一键量化](../user_guide/feature_guide/quick_quantization_v1/usage.md)
- [AISBench TextVQA 配置](https://github.com/AISBench/benchmark/tree/7dc0ce231c63b596bdb1a2e8b987a887bb756f72/ais_bench/benchmark/configs/datasets/textvqa)
- [vLLM-Ascend 0.21.0rc 安装指南](https://docs.vllm.ai/projects/ascend/en/releases-v0.21.0rc/installation.html)
- [vLLM-Ascend 0.21.0rc 性能测试](https://docs.vllm.ai/projects/ascend/en/releases-v0.21.0rc/developer_guide/performance_and_debug/performance_benchmark.html)
- [vLLM-Ascend 0.21.0rc Qwen3.6-35B-A3B 部署与性能调优样例](https://docs.vllm.ai/projects/ascend/en/releases-v0.21.0rc/tutorials/models/Qwen3.6-35B-A3B.html)
- [vLLM 0.21.0 `bench serve` 与 `custom_mm` 参数](https://docs.vllm.ai/en/v0.21.0/benchmarking/cli/)
