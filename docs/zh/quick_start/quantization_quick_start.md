# msModelSlim 快速入门

## 1. 概述

msModelSlim 是昇腾生态下的高性能模型压缩工具，支持稠密LLM、MoE及多模态模型的量化与压缩，本文将以 Qwen3.6-27B 为例，带你完成量化并基于 vllm-ascend 进行推理，直观体验高效的模型量化和部署的能力。

**体验地图（核心操作约需 10 分钟，去掉镜像和模型文件下载等待时间）**

| 步骤 | 环节     | 核心工具              |       操作耗时       | 原理学习  |
|:--:|:-------|:------------------|:----------------:|:-----:|
| 1  | 容器环境准备 | CANN 容器           | 约 3 分钟（取决实际网络速度） | 5 分钟  |
| 2  | 模型文件准备 | modelscope             | 约 5 分钟（取决实际网络速度） | 2 分钟  |
| 2  | 模型量化   | msmodelslim quant |       5 分钟       | 5 分钟  |
| 3  | 量化结果验证 | vllm-ascend       |       5 分钟       | 10 分钟 |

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
source /dev/stdin <<< "$(dev_id=$(lspci -n -D | grep -o '19e5:d[0-9a-f]\{3\}' | head -n1 | cut -d: -f2); case "$dev_id" in 'd802' ) echo "export MY_STUDY_VAR_CANN_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-openeuler24.03-py3.11-devel; export MY_CHIP_NAME=910B";; 'd803' ) echo "export MY_STUDY_VAR_CANN_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-a3-openeuler24.03-py3.11-devel; export MY_CHIP_NAME=A3";; 'd806' ) echo "export MY_STUDY_VAR_CANN_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-950-openeuler24.03-py3.11-devel; export MY_CHIP_NAME=950";; * ) echo "unset MY_STUDY_VAR_CANN_IMAGE MY_CHIP_NAME; echo >&2; echo -e '\033[31m[FAIL] Get device ID: $dev_id. Learning is not supported in the current environment.\033[0m' >&2";; esac)"
[ -n "$MY_STUDY_VAR_CANN_IMAGE" ] && echo -e "\e[32m[PASS] Successfully identified chip [$MY_CHIP_NAME] and auto-selected image:\n    $MY_STUDY_VAR_CANN_IMAGE\e[0m"
```

> [!NOTE]说明
>
> **命令原理**
>
> 通过 `lspci` 获取 NPU 的 PCI ID，自动匹配 CANN 官方镜像，并将镜像地址赋给环境变量 `MY_STUDY_VAR_CANN_IMAGE`，供后续使用。  
> 所有镜像均来自华为云 AscendHub 上发布的 CANN 官方镜像。如需了解镜像详情，请参阅 [CANN 官方镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)。

若命令执行后输出 `[PASS]`，则表示执行成功；若输出 `[FAIL]`，可能原因如下：

1. 硬件不在本教程支持范围内：本学习环境仅支持昇腾 A2、A3 及 950 系列产品，请切换至兼容的硬件环境后重试；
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
pip install --no-cache-dir --only-binary=:all: "torch==2.9.0+cpu" "torchvision==0.24.0" "torchaudio==2.9.0" --find-links https://mirrors.aliyun.com/pytorch-wheels/cpu
pip install --no-cache-dir --only-binary=:all: "torch-npu==2.9.0.post2"
pip install modelscope
pip install transformers==5.2.0
pip install https://ascend-package.obs.cn-north-4.myhuaweicloud.com/mindstudio_version/26.1.0/B091/x86_64/msmodelslim-26.1.0-py3-none-any.whl
```

若因处于企业内网导致安装失败，请参考 [第 3.3 节](#33-离线安装-python-依赖) 的解决方案。

#### 2.1.7 容器内：检查环境安装正确性

安装完成后执行环境检查命令：

```bash
python3 -c 'import torch, torch_npu; assert torch.npu.is_available(), "NPU is unavailable"; print("PyTorch:", torch.__version__)' && msmodelslim --help >/dev/null && echo -e "\e[32m[PASS] NPU environment and msmodelslim check passed.\e[0m"
```

若显示 `[PASS]`，表示 NPU 环境、Python 依赖和 msModelSlim 均已正常配置，可以继续进行下一步操作。

### 2.2 执行量化

#### 2.2.1 准备模型文件

执行以下命令下载模型文件，文件大于约 50 G，耗时取决于实际网速（千兆带宽下约耗时 10 分钟）：

```bash
modelscope download --model Qwen/Qwen3.6-27B --local_dir ~/model/Qwen3.6-27B
```

#### 2.2.2 执行模型量化

使用一键量化功能量化模型，系统会自动匹配最佳实践配置，量化方式采用 w8a8：

```bash
msmodelslim quant --model_path ~/model/Qwen3.6-27B --save_path ~/qwen36_27b_w8a8 --device npu:0 --model_type Qwen3.6-27B --quant_type w8a8 --trust_remote_code True
```

执行时间大约 5 分钟，请耐心等待。

#### 2.2.3 查看量化输出结果

量化完成后，在保存路径目录下会生成量化权重及相关配置文件，3个标记量化的为主要量化相关配置文件，其他文件为模型推理所需的配置和词汇表文件，来自原始浮点目录（不同模型可能略不同，仅供参考）：

```text
~/qwen36_27b_w8a8
|-- Qwen3.6-27B_best_practice.yaml                      # 【量化】一键量化配置文件：记录本次量化所使用的完整配置信息，可用于复现该量化权重
|-- quant_model_description.json                        # 【量化】量化权重描述文件：包含量化参数和配置信息，描述了每个权重的量化类型（W8A8、FLOAT 等）
|-- quant_model_weights-00001-of-00009.safetensors      # 【量化】量化权重文件：实际的量化模型权重文件
|-- chat_template.jinja                                 # 【原始】对话模板文件
|-- config.json                                         # 【原始】模型配置文件
|-- configuration.json                                  # 【原始】模型框架配置文件
|-- generation_config.json                              # 【原始】生成配置文件
|-- preprocessor_config.json                            # 【原始】预处理器配置文件
|-- tokenizer.json                                      # 【原始】分词器词汇表
|-- tokenizer_config.json                               # 【原始】分词器配置文件
`-- vocab.json                                          # 【原始】词汇映射文件
```

对比一下大小可看到量化的效果：

```bash
du -sh ~/model/Qwen3.6-27B
du -sh ~/qwen36_27b_w8a8
```

可以看到量化权重文件大小比原始权重文件由50+G降为30+G，说明模型已量化成功。

### 2.3 量化模型功能验证

执行如下命令，根据输出提示，选择对应方法执行量化模型功能验证：

```bash
dev_id=$(lspci -n -D | grep -o '19e5:d[0-9a-f]\{3\}' | head -n1 | cut -d: -f2); [ "$dev_id" == "d802" ] && echo -e "\033[32m请使用第一节方法\033[0m" || echo -e "\033[32m使用第二节方法\033[0m"
```


使用 vllm-ascend 部署量化模型并完成一次推理验证。

#### 2.3.1 二进制安装vllm

##### 2.3.1.1 安装系统运行依赖

```bash
dnf install -y clang numactl jemalloc
```

##### 2.3.1.2 安装 vLLM 和 vllm-ascend


> [!NOTE]说明
>
> 由于 vLLM 官方 wheel 声明了 triton 等仅支持 x86_64/CUDA 的不兼容依赖且与 vllm-ascend 存在 OpenCV 版本冲突，因此必须先以 --no-deps 安装核心包骨架，再通过脚本读取元数据并手动过滤掉 torch、标准 triton、arctic-inference 等错误依赖，精准保留 Ascend 适配组件及多模态支持，以避免 pip 自动解析拉入错误包导致环境不可用。


```bash
pip install --no-cache-dir --only-binary=:all: --no-deps "vllm==0.18.0" "vllm-ascend==0.18.0"
```

根据 wheel 元数据自动安装其余依赖，执行以下命令从 `METADATA` 中提取依赖列表，过滤掉不兼容的包，再精确安装这些依赖：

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
pip install --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 --only-binary=:all: -r /tmp/vllm_deps.txt
```

##### 2.3.1.3 安装triton：用 triton-ascend 替换标准 Triton

```bash
pip uninstall -y triton triton-ascend
pip install --no-cache-dir --only-binary=:all: --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple "triton-ascend==3.2.1"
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
print("[PASS]: vLLM环境安装完成")
PY
```

> [!NOTE]说明
>
> 版本校验确保没有因依赖解析导致某个包被意外升级/降级。`torch==2.9.0+cpu` 的 `+cpu` 后缀尤其重要——如果装成了 `2.9.0`（无后缀），说明可能拉到了带 CUDA 依赖的版本。

#### 2.3.2 源码安装vLLM

##### 2.3.2.1 下载源码

```bash
cd ~
git clone --depth 1 --branch v0.18.0 https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend
git submodule update --init --recursive
```

##### 2.3.2.2 安装依赖

```bash
pip install --no-cache-dir --only-binary=:all: --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple "triton-ascend==3.2.1"
```

##### 2.3.2.3 源码适配

修复 CANN 9.0.0 兼容性:

```bash
sed -i '/RT_LIMIT_TYPE_SIMT_WARP_STACK_SIZE/d' /usr/local/python3.11.15/lib/python3.11/site-packages/triton/backends/ascend/npu_utils.cpp
```

使能triton-ascend，激活 NPU 的高性能计算能力：

```bash
sed -i '1i import triton; import vllm.triton_utils as tu, vllm.triton_utils.importing as tui; tu.triton=tui.triton=triton; tu.tl=tui.tl=triton.language; tu.HAS_TRITON=tui.HAS_TRITON=True' vllm_ascend/__init__.py
```

修改原因：vLLM 框架高度依赖标准的 Triton 库（针对 GPU）来执行 FlashAttention 等高性能底层算子。在华为昇腾环境中，为避免底层文件冲突，必须使用华为专属的 triton-ascend 替代标准版。

然而，标准版的缺失会触发 vLLM 的保护降级机制，使其加载无效的空占位符并彻底关闭硬件加速（设 HAS_TRITON=False）。此代码的作用是在 vLLM 初始化前，强制将华为版 Triton 注入到框架的命名空间中，并篡改标志位为 True。通过这种环境“伪装”，成功绕过框架的硬件校验，从而顺利激活 NPU 的高性能计算能力。

##### 2.3.2.4 编译安装

```bash
pip install -e ~/vllm-ascend
```

```bash
pip install --no-cache-dir --only-binary=:all: --no-deps "vllm==0.18.0"
```

根据 wheel 元数据自动安装其余依赖，执行以下命令从 `METADATA` 中提取依赖列表，过滤掉不兼容的包，再精确安装这些依赖：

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
pip install --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 --only-binary=:all: -r /tmp/vllm_deps.txt
```

#### 2.3.3 启动服务

在 Ascend 设备上使用 vllm-ascend 提供在线服务时，可执行：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
vllm serve ~/qwen36_27b_w8a8 \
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
> **启动过程中会报错：`Failed to import Triton kernels`？**  
> 此为 vLLM 的探测性日志，不影响实际功能。该提示仅表明标准 NVIDIA/通用 Triton 算子不可用，系统已自动加载昇腾专用的 ACL Graph 图加速后端，对模型推理、量化精度及业务运行均无影响，可安全忽略。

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

出现如下信息时，则表示服务启动成功：

```text
(APIServer pid=6036) INFO:     Started server process [6036]
(APIServer pid=6036) INFO:     Waiting for application startup.
(APIServer pid=6036) INFO:     Application startup complete.
```

#### 2.3.4 推理

服务成功启动后，可以通过 HTTP 接口发起推理请求，再打开1个新的终端，在宿主机或容器中都可以，执行以下命令，发起推理请求：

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

第一次请求会有延迟，因为当模型第一次运行到某些复杂算子（如 FlashAttention）时，Triton 编译器会在后台进行动态编译和自动调优（Autotuning），后续请求会快起来，返回如下信息则表明推理成功：

```text
{"id":"cmpl-a3a828b06015b163","object":"text_completion","created":1784532512,"model":"qwen3.6","choices":[{"index":0,"text":"\n\n<think>\nHere's ......
```

### 2.4 后续进阶路径

恭喜您完成量化快速入门体验，您已掌握 msModelSlim 一键量化和 vllm-ascend 部署量化模型及推理的基础使用方法。如需深入了解其功能用法，请参考：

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
    model=os.path.expanduser("~/qwen36_27b_w8a8"),  # msModelSlim 量化输出目录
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
