# 量化快速入门

## 1. 概述

下面将以 Qwen3.6-27B 为例完成量化并基于 vllm-ascend 完成一次推理。

**体验地图（核心操作约需 15 分钟）**

| 步骤 | 环节 | 核心工具 | 操作耗时 | 原理学习 |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 环境准备 | CANN 容器 | 5 min | 5 min |
| 2 | 模型量化 | msmodelslim quant | 5 min | 5 min |
| 3 | 量化结果验证 | vllm-ascend | 5 min | 5 min |

## 2. 操作步骤

### 2.1 环境准备（必做）

🛑 **本节为强制前置步骤！跳过本节可能导致后续多项操作失败。**

本教程**仅支持**在标准化 CANN 容器中执行，不支持直接在裸机、虚拟机或其他非标准容器环境中执行。

#### 2.1.1 前置条件

开始前，请确认服务器满足以下要求：

| 项目 | 要求 | 验证方法 |
| --- | --- | --- |
| **硬件算力** | Linux 服务器配备至少 1 张 NPU 卡，驱动与固件已安装 | 执行 `npu-smi info`，确认 NPU 卡状态正常 |
| **容器运行** | 已安装并运行 Docker（建议版本 ≥ 18.0） | 执行 `docker ps`，无报错即表示服务正常启动 |
| **脚本执行** | 宿主机已安装 Python 3 | 在宿主机执行 `python3 -V`，有版本信息输出即表示已安装 |
| **网络通信** | 已安装 curl（任意版本） | 执行 `curl -V`，有版本信息输出即表示已安装 |

> 👉 确认前置条件满足后，若环境具备公网访问能力，本章 NPU 侧命令可全程直接 **Copy/Paste** 执行，无需手动输入或拼接，以避免因输入错误导致命令执行失败。

#### 2.1.2 宿主机：自动识别并配置镜像环境变量

在宿主机执行以下命令（该命令依次完成：读取 NPU PCI ID，匹配镜像版本，写入环境变量供后续流程使用）：

```bash
source /dev/stdin <<< "$(dev_id=$(lspci -n -D | grep -o '19e5:d[0-9a-f]\{3\}' | head -n1 | cut -d: -f2); case "$dev_id" in 'd500' ) echo "export MY_STUDY_VAR_CANN_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-310p-openeuler24.03-py3.11-devel; export MY_CHIP_NAME=310P";; 'd802' ) echo "export MY_STUDY_VAR_CANN_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-openeuler24.03-py3.11-devel; export MY_CHIP_NAME=910B";; 'd803' ) echo "export MY_STUDY_VAR_CANN_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-a3-openeuler24.03-py3.11-devel; export MY_CHIP_NAME=A3";; 'd806' ) echo "export MY_STUDY_VAR_CANN_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-950-openeuler24.03-py3.11-devel; export MY_CHIP_NAME=950";; * ) echo "unset MY_STUDY_VAR_CANN_IMAGE MY_CHIP_NAME; echo >&2; echo -e '\033[31m[FAIL] Get device ID: $dev_id. Learning is not supported in the current environment.\033[0m' >&2";; esac)"
[ -n "$MY_STUDY_VAR_CANN_IMAGE" ] && echo -e "\e[32m[PASS] Successfully identified chip [$MY_CHIP_NAME] and auto-selected image:\n    $MY_STUDY_VAR_CANN_IMAGE\e[0m"
```

> [!NOTE]说明
>
> **命令原理**
>
> 通过 `lspci` 获取 NPU 的 PCI ID，自动匹配 CANN 官方镜像，并将镜像地址赋给环境变量 `MY_STUDY_VAR_CANN_IMAGE`，供后续使用。  
> 所有镜像均来自华为云 AscendHub 上发布的 CANN 官方镜像。如需了解镜像详情，请参阅 [CANN 官方镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)。

若命令执行后输出 `[PASS]`，则表示执行成功；若输出 `[FAIL]`，可能原因如下：

1. 硬件不在本教程支持范围内：本学习环境仅支持昇腾 310P、A2、A3 及 950 系列产品，请切换至兼容的硬件环境后重试；
2. 底层环境异常：未安装 `lspci`，或当前用户无法通过 `lspci -n -D` 查询 NPU PCI ID，请联系环境管理员确认底层环境。

#### 2.1.3 宿主机：拉取镜像

在宿主机执行：

```bash
docker pull ${MY_STUDY_VAR_CANN_IMAGE}
```

若因处于企业内网导致拉取失败，请参考 [第 3.1 节](#31-docker-镜像在隔离内网的获取方法) 的解决方案。

#### 2.1.4 宿主机：下载容器启动脚本

在宿主机执行：

```bash
cd ~ && curl -fLO --retry 3 https://inst.obs.cn-north-4.myhuaweicloud.com/env/ctr_in.py && chmod +x ctr_in.py
```

若因网络限制无法下载，请参考 [第 3.2 节](#32-传输容器启动脚本) 的解决方案。

#### 2.1.5 宿主机：启动容器

在宿主机执行以下命令，并根据终端提示确认容器创建信息：

```bash
~/ctr_in.py ${MY_STUDY_VAR_CANN_IMAGE}
```

**预期结果**：终端显示类似以下的 root Shell 提示符，表示容器已成功启动并进入容器：

```text
[root@xxxxxx ~]#
```

若提示错误或出现容器选择界面，请返回 [第 2.1.2 节](#212-宿主机自动识别并配置镜像环境变量)，确认命令输出 `[PASS]`，再重新启动容器。

#### 2.1.6 容器内：安装 Python 依赖和 msModelSlim

在容器内执行以下命令：

```bash
pip install --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 --only-binary=:all: "torch==2.9.0+cpu" "torchvision==0.24.0" "torchaudio==2.9.0" --find-links https://mirrors.aliyun.com/pytorch-wheels/cpu
pip install --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 --only-binary=:all: "torch-npu==2.9.0.post2"
pip install modelscope
pip install transformers==5.2.0
pip install https://ascend-package.obs.cn-north-4.myhuaweicloud.com/mindstudio_version/26.1.0/B091/x86_64/msmodelslim-26.1.0-py3-none-any.whl
```

若因处于企业内网导致安装失败，请参考 [第 3.3 节](#33-离线安装-python-依赖) 的解决方案。

#### 2.1.7 容器内：检查环境安装正确性

安装完成后执行环境检查命令：

```bash
python3 -c 'import torch, torch_npu; assert torch.npu.is_available(), "NPU is unavailable"; print("PyTorch:", torch.__version__)' && msmodelslim --help >/dev/null && echo -e "\e[32m[PASS] NPU environment check passed.\e[0m"
```

若显示 `[PASS]`，表示 NPU 环境、Python 依赖和 msModelSlim 均已正常配置，可以继续进行下一步操作。

### 2.2 量化

#### 2.2.1 准备模型

```bash
modelscope download --model Qwen/Qwen3.6-27B --local_dir ~/model/Qwen/Qwen3.6-27B
```

#### 2.2.2 模型量化

使用一键量化功能量化模型，系统会自动匹配最佳实践配置，量化方式采用 w8a8：

```bash
msmodelslim quant --model_path ~/model/Qwen/Qwen3.6-27B --save_path ~/quant_output --device npu:0 --model_type Qwen3.6-27B --quant_type w8a8 --trust_remote_code True
```

其中：

- `--model_path` 为 Qwen3.6-27B 原始浮点权重路径
- `--save_path` 为用户自定义的量化权重保存路径

#### 2.2.3 量化结果输出

量化完成后，在保存路径目录下会生成量化权重及相关配置文件。

对比一下大小：

```bash
du -sh ~/model/Qwen/Qwen3.6-27B
du -sh ~/quant_output
```

可以看到量化权重文件大小比原始权重文件由50+G降为30+G，说明模型已量化成功。

生成的量化模型目录中的文件分别说明如下（不同模型可能略不同，仅供参考）：

```text
|-- Qwen3.6-27B_best_practice.yaml                      # 量化配置协议文件
|-- chat_template.jinja                                 # 原始对话模板文件
|-- config.json                                         # 原始模型配置文件
|-- configuration.json                                  # 原始模型框架配置文件
|-- generation_config.json                              # 原始生成配置文件
|-- merges.txt                                          # 原始 BPE 合并规则文件
|-- preprocessor_config.json                            # 原始预处理器配置文件
|-- quant_model_description.json                        # 量化权重描述文件
|-- quant_model_weights-00001-of-00009.safetensors      # 量化权重文件
|-- quant_model_weights-00002-of-00009.safetensors      # 量化权重文件
|-- quant_model_weights.safetensors.index.json          # 量化权重分片索引文件
|-- tokenizer.json                                      # 原始分词器词汇表
|-- tokenizer_config.json                               # 原始分词器配置文件
|-- video_preprocessor_config.json                      # 原始视频预处理器配置文件（多模态模型）
`-- vocab.json                                          # 原始词汇映射文件（部分模型）
```

文件说明

- `quant_model_description.json`（或 `quant_model_description_{quant_type}.json`）- 包含量化参数和配置信息，描述了每个权重的量化类型（W8A8、FLOAT 等）
- `quant_model_weight_{quant_type}.safetensors` - 实际的量化模型权重文件
- `{model_type}_best_practice.yaml` - 记录本次量化所使用的完整配置信息，可用于复现该量化权重
- 其他文件为模型推理所需的配置和词汇表文件，来自原始浮点目录

### 2.3 量化结果验证

使用 vllm-ascend 部署量化模型并完成一次推理验证。

#### 2.3.1 安装vllm

##### 2.3.1.1 安装系统运行依赖

```bash
dnf install -y clang numactl jemalloc
```

##### 2.3.1.2 安装 vLLM 和 vllm-ascend

```bash
pip install --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 --only-binary=:all: --no-deps "vllm==0.18.0" "vllm-ascend==0.18.0"
```

> [!NOTE]说明
>
> `--no-deps` 用于跳过 vLLM 声明的与 Ascend 不兼容的依赖（如 `triton`），后续步骤手动安装兼容依赖。`vllm-ascend` 是华为维护的插件包，将 vLLM 推理后端适配为 Ascend NPU。


**根据 wheel 元数据自动安装其余依赖**

先运行以下 Python 脚本，从 `vllm` 和 `vllm-ascend` 的 `METADATA` 中提取依赖列表，过滤掉不兼容的包，生成 `/tmp/vllm_deps.txt`：

```bash
python3 - <<'PY'
from importlib.metadata import requires
try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name

blocked = {
    "arctic-inference",
    "torch", "torch-npu", "torchvision", "torchaudio",
    "triton", "triton-ascend", "vllm", "vllm-ascend",
}
selected = []
for package in ("vllm", "vllm-ascend"):
    for raw in requires(package) or ():
        req = Requirement(raw)
        name = canonicalize_name(req.name)
        if name in blocked:
            continue
        if req.marker and not req.marker.evaluate({"extra": "audio"}):
            continue
        # 通用 vLLM 与 Ascend wheel 的 OpenCV 约束冲突，采用 Ascend 定义
        if package == "vllm" and name == "opencv-python-headless":
            continue
        selected.append(str(req))

with open("/tmp/vllm_deps.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(dict.fromkeys(selected)) + "\n")
PY
```

然后安装这些依赖：

```bash
pip install --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 --only-binary=:all: -r /tmp/vllm_deps.txt
```

> [!NOTE]说明
>
> 脚本从已安装 wheel 的 `METADATA` 中提取依赖列表，过滤掉已手动安装的 `torch*`、不兼容的 `triton`/`arctic-inference` 及循环依赖，仅安装剩余兼容依赖。


##### 2.3.1.3 安装triton：用 triton-ascend 替换标准 Triton

```bash
pip install --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 --only-binary=:all: --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple "triton-ascend==3.2.1"
```

> [!NOTE]说明
>
> 标准 `triton` 仅支持 x86_64 + CUDA，`triton-ascend` 是华为为 Ascend NPU 实现的兼容层。先卸载标准 `triton` 以避免命名空间冲突。


##### 2.3.1.4 验证安装

然后运行版本校验：

```bash
python3 - <<'PY'
from importlib.metadata import version
import torch, torch_npu, vllm, vllm_ascend

expected = {
    "torch": "2.9.0+cpu",
    "torch-npu": "2.9.0.post2",
    "torchvision": "0.24.0",
    "torchaudio": "2.9.0",
    "vllm": "0.18.0",
    "vllm-ascend": "0.18.0",
    "triton-ascend": "3.2.1",
}
for name, wanted in expected.items():
    actual = version(name)
    assert actual == wanted, f"{name}: 期望 {wanted}，实际 {actual}"
    print(f"{name}=={actual}")
print("环境安装完成")
PY
```

> [!NOTE]说明
>
> 版本校验确保没有因依赖解析导致某个包被意外升级/降级。`torch==2.9.0+cpu` 的 `+cpu` 后缀尤其重要——如果装成了 `2.9.0`（无后缀），说明可能拉到了带 CUDA 依赖的版本。

#### 2.3.2 启动服务

在 Ascend 设备上使用 vllm-ascend 提供在线服务时，可执行：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
vllm serve ~/quant_output \
    --host 0.0.0.0 \
    --port 8000 \
    --data-parallel-size 1 \
    --tensor-parallel-size 2 \
    --seed 1024 \
    --quantization ascend \
    --served-model-name Qwen3.6-27B-w8a8 \
    --max-num-seqs 32 \
    --max-model-len 8192 \
    --max-num-batched-tokens 8096 \
    --trust-remote-code \
    --gpu-memory-utilization 0.90 \
    --no-enable-prefix-caching \
    --speculative_config '{"method": "qwen3_5_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --additional-config '{"enable_cpu_binding":true}' \
    --async-scheduling
```

> [!NOTE]说明
> 
> **启动过程中会报错：Failed to import Triton kernels，可以忽略**  
> 这属于vLLM的“探测性报错”。vLLM 只是通过报错告诉你：“我无法使用传统的英伟达/标准 Triton 算子加速流”，但紧接着它就转手用上了华为昇腾专门为它量身定制的 ACL Graph 图加速。 
> 所以，这个错误纯粹是一个“视觉污染”，对实际的模型推理功能、量化精度和整体业务完全没有伤害。你可以放心忽略它，服务该怎么用就怎么用。

启动大约需要5分钟左右，主要步骤如下，请耐心等待：
| 步骤与阶段 | 耗时估计 | 核心说明 |
| --- | --- | --- |
| **1. 解析配置分词** *(准备)* | 毫秒级（极快） | 读取 Tokenizer，准备文本与 Token 互译。 |
| **2. 物理设备握手** *(基础)* | 约 15 秒 | 容器激活 NPU 插件，多卡分布式（HCCL）建立网络。 |
| **3. 绑定亲和核心** *(优化)* | 毫秒级（极快） | CPU 核心与 NPU 建立 NUMA 近端绑定，消灭数据传输延迟。 |
| **4. 快速加载权重** *(装载)* | **10 秒** *(基于本地缓存)* | 在极短时间内将 36GB 主模型权重分片读入显存。 |
| **5. 共享嵌入权重** *(特化)* | **1 秒** *(Drafter 加载)* | MTP 独有，主、草模型共享词表显存。 |
| **6. 编译算子网络** *(编译)* | **约 90 秒** *(77.74s + 3.15s)* | CANN 编译器将 Python 网络固化为 NPU 静态二进制图。 |
| **7. 分配显存缓存** *(划界)* | 毫秒级（极快） | 锁定 6.01 GB 剩余显存作为 KV Cache，确定服务最大并发度。 |
| **8. 捕获静态图轨** *(热身)* | **120 秒** *(CUDA/NPU Graph)* | 固化 15 种常用 Batch 大小的执行路径，对外开放 Web API 端口。 |


说明：

- `model` 路径 `~/quant_output` 即为 msModelSlim 输出的量化模型目录。
- `--quantization ascend`：指定使用适配 Ascend 的量化推理后端，加载由 msModelSlim 生成的权重。
- 其余参数（如 `--max-model-len`）可根据实际业务场景调整。

服务启动后，可以通过 HTTP 接口发起推理请求，例如：


#### 2.3.3 推理

再打开1个新的终端，在宿主机或容器中都可以，执行以下命令，发起推理请求：

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "Qwen3.6-27B-w8a8",
        "prompt": "what is large language model?",
        "max_tokens": 128,
        "top_p": 0.95,
        "top_k": 40,
        "temperature": 0.0
      }'
```

其中：

- `model` 字段需要与 `--served-model-name` 保持一致。
- 推理时仅需指定量化后模型目录，无需再传入原始浮点权重。

### 2.4 后续进阶路径

恭喜您完成量化快速入门体验，您已掌握 msModelSlim 一键量化和 vllm-ascend 部署的基础使用方法。如需深入了解其功能用法，请参考：

- 《[量化配置协议说明](../user_guide/quant_config_instruct.md)》
- 《[自定义量化流程](../user_guide/custom_quant_instruct.md)》
- 《[支持模型列表](../user_guide/supported_models.md)》

## 3. 附录 A：内网环境无公网访问权限的应对方案

### 3.1 Docker 镜像在隔离内网的获取方法

**方案一：配置 Docker 代理直接拉取**

适用于大多数 Linux 发行版且 Docker 版本 ≥ 18.0 的环境（不保证所有场景兼容）。若遇异常，请结合实际情况调整。

编辑 Docker 服务代理配置文件 `/etc/systemd/system/docker.service.d/http-proxy.conf`，内容示例如下（请根据实际环境替换用户名、密码、代理地址及端口）：

```text
[Service]
Environment="HTTP_PROXY=http://username:password@proxy.example.com:8080"
Environment="HTTPS_PROXY=http://username:password@proxy.example.com:8080"
Environment="NO_PROXY=localhost,127.0.0.1,.example.com"
```

保存后重载并重启 Docker 服务：

```bash
sudo systemctl daemon-reload
sudo systemctl restart docker
```

随后即可正常执行 `docker pull`。

**方案二：离线导入 CANN 镜像**

如果代理方案不可行，请先在内网 NPU 服务器上执行 [第 2.1.2 节](#212-宿主机自动识别并配置镜像环境变量)，并记录 `MY_STUDY_VAR_CANN_IMAGE` 的完整值。然后登录一台具备公网访问能力且 CPU 架构相同的中转机，将下方 `CANN_IMAGE` 的值替换为刚才记录的镜像地址并执行命令：

```bash
CANN_IMAGE='完整镜像地址'
docker pull "${CANN_IMAGE}"
docker save -o cann.tar "${CANN_IMAGE}"
```

将 `cann.tar` 通过 U 盘等方式传输至内网服务器后，在内网服务器执行以下命令加载：

```bash
docker load -i cann.tar
docker images | grep cann
```

加载完成后，继续完成 [第 3.2 节](#32-传输容器启动脚本)，再返回 [第 2.1.5 节](#215-宿主机启动容器) 启动容器。如果已切换宿主机 Shell，请重新执行第 2.1.2 节中的命令以恢复镜像环境变量。

### 3.2 传输容器启动脚本

在可访问当前网页的浏览器中输入如下链接，下载 `ctr_in.py` 脚本文件，并将其手动复制至内网服务器的 `~/` 目录：

```text
https://inst.obs.cn-north-4.myhuaweicloud.com/env/ctr_in.py
```

复制完成后，在内网服务器的宿主机上执行：

```bash
cd ~
chmod +x ctr_in.py
ls -l ctr_in.py
```

确认 `ctr_in.py` 存在且具有执行权限后，返回 [第 2.1.5 节](#215-宿主机启动容器) 启动容器。

### 3.3 离线安装 Python 依赖

优先使用内网 pip 源安装依赖。若没有可用的内网软件源，请在具备公网访问能力、与内网 NPU 服务器的 CPU 架构和 Python 版本均相同的中转环境中，按以下方式下载所需安装包：

```bash
mkdir -p offline_wheels
python3 -m pip download xxx --dest offline_wheels
```

将 `offline_wheels` 目录传输到内网服务器并复制到容器的用户主目录，然后在容器内执行：

```bash
pip3 install --no-index --find-links="${HOME}/offline_wheels" xxx
```

安装完成后，返回 [第 2.1.7 节](#217-容器内检查环境安装正确性) 执行验证命令，无需再次执行联网安装命令。

## 4. 附录 B：离线推理

如果希望在 Python 脚本中直接加载量化后模型进行离线推理，可以使用 vllm-ascend 的 `LLM` 接口：

```python
import os

from vllm import LLM, SamplingParams

prompts = [
    "Hello, my name is",
    "The future of AI is",
]

sampling_params = SamplingParams(
    temperature=0.6,
    top_p=0.95,
    top_k=40,
)

llm = LLM(
    model=os.path.expanduser("~/quant_output"),  # msModelSlim 量化输出目录
    max_model_len=4096,
    quantization="ascend",                # 启用 Ascend 量化推理
)

outputs = llm.generate(prompts, sampling_params)
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

要点说明：

- `model` 依然指向量化后权重所在目录。
- `quantization="ascend"` 必须显式设置，以启用 Ascend 量化推理路径。
- 其余采样参数可根据业务调整。

## 5. 常见问题（FAQ）

### 5.1 退出容器后如何重新进入？

在宿主机上选择以下任一方法重新进入容器：

**方法一（推荐）：使用容器启动脚本**

```bash
~/ctr_in.py
```

根据提示选择目标容器；若仅有一个可进入的容器，脚本会自动进入该容器。

**方法二：使用 Docker 原生命令**

```bash
docker exec -it alice_YYMMDD_HHMMSS bash
```

请将 `alice_YYMMDD_HHMMSS` 替换为实际容器名称。可先执行 `docker ps` 查看正在运行的容器及其名称。

### 5.2 执行 Docker 命令时提示 permission denied 如何处理？

当前用户可能未加入 Docker 用户组。可使用 root 权限在宿主机执行：

```bash
sudo usermod -aG docker "${USER}"
```

执行后需退出当前用户会话并重新登录，或执行以下命令使用户组变更立即生效：

```bash
newgrp docker
```

完成后执行 `docker ps` 验证 Docker 命令是否可正常使用。不建议以 root 用户身份进行日常操作。Docker 用户组具有较高的系统权限，请仅将可信用户加入该用户组。
