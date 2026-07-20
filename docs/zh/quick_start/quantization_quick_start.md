# 量化快速入门

## 1. 概述

下面将以 Qwen2.5-7B-Instruct 为例完成量化并基于vllm-ascend完成一次推理。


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

#### 2.1.6 容器内：安装 Python 依赖和 msProbe

在容器内执行以下命令：

```bash
pip install --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 --only-binary=:all: \
  "torch==2.9.0+cpu" "torchvision==0.24.0" "torchaudio==2.9.0" \
  --find-links https://mirrors.aliyun.com/pytorch-wheels/cpu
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

若显示 `[PASS]`，表示 NPU 环境、Python 依赖、msProbe 和 TensorBoard 均已正常配置，可以继续进行下一步操作。

### 2.2 量化

#### 2.2.1 准备模型

```bash
modelscope download --model ~/model/Qwen/Qwen3.6-27B
```

#### 2.2.2 模型量化

使用一键量化功能量化模型，系统会自动匹配最佳实践配置，量化方式采用 w8a8：

```bash
msmodelslim quant --model_path ~/model/Qwen/Qwen3.6-27B --save_path ~/quant_output --device npu:0 --model_type Qwen3.6-27B --quant_type w8a8 --trust_remote_code True 
```

其中：

- `${MODEL_PATH}` 为 Qwen2.5-7B-Instruct 原始浮点权重路径
- `${SAVE_PATH}` 为用户自定义的量化权重保存路径

#### 2.2.3 量化结果输出

量化完成后，在保存路径目录下会生成量化权重及相关配置文件。不同量化方式的输出文件略有差异，分别说明如下：

```tex
├── config.json                          # 原始模型配置文件
├── generation_config.json               # 原始生成配置文件
├── quant_model_description.json         # 量化权重描述文件
├── quant_model_weight_w8a8.safetensors  # 量化权重文件
├── tokenizer_config.json                # 原始分词器配置文件
├── tokenizer.json                       # 原始分词器词汇表
├── {model_type}_best_practice.yaml      # 量化配置协议文件
└── vocab.json                           # 原始词汇映射文件（部分模型）
```

文件说明

- `quant_model_description.json`（或 `quant_model_description_{quant_type}.json`）- 包含量化参数和配置信息，描述了每个权重的量化类型（W8A8、FLOAT 等）
- `quant_model_weight_{quant_type}.safetensors` - 实际的量化模型权重文件
- `{model_type}_best_practice.yaml`（仅一键量化生成）- 记录本次量化所使用的完整配置信息，可用于复现该量化权重
- 其他文件为模型推理所需的配置和词汇表文件，来自原始浮点目录

### 2.3 量化结果验证

使用vllm来部署量化模型


#### 2.3.1 安装vllm

##### 2.3.1.1 安装系统运行依赖

```bash
dnf install -y clang numactl jemalloc
```

##### 2.3.1.2 安装 vLLM 和 vllm-ascend

```bash
python3 -m pip --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 \
  install --only-binary=:all: \
  --index-url https://repo.huaweicloud.com/repository/pypi/simple \
  --no-deps \
  "vllm==0.18.0" "vllm-ascend==0.18.0"
```

**原理：**

- `--no-deps` 是关键：vLLM 的 wheel 元数据中声明了 `triton`（x86_64 only）等与 aarch64/Ascend 不兼容的依赖。如果让 pip 自动解析，会拉入错误的包。
- 先装包骨架，下一步再根据元数据**手动筛选**安装剩余依赖。
- `vllm-ascend` 是华为维护的插件包，将 vLLM 的推理后端从 CUDA 替换为 Ascend NPU（通过注册自定义 ModelRunner、Attention backend 等）。


**根据 wheel 元数据自动安装其余依赖**

先运行以下 Python 脚本，从 `vllm` 和 `vllm-ascend` 的 `METADATA` 中提取依赖列表，过滤掉不兼容的包，生成 `requirements.txt`：

```bash
python3 - <<'PY'
from importlib.metadata import requires
try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name
import sys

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
python3 -m pip --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 \
  install --only-binary=:all: \
  --index-url https://repo.huaweicloud.com/repository/pypi/simple \
  -r /tmp/vllm_deps.txt

python3 -m pip --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 \
  install --only-binary=:all: \
  --index-url https://repo.huaweicloud.com/repository/pypi/simple \
  modelscope
```

**原理：**

- `importlib.metadata.requires()` 读取已安装 wheel 的 `METADATA` 文件中的 `Requires-Dist` 字段，这是 pip 解析依赖的同一数据源。
- **blocked 集合**排除的包：
  - `torch*`：已在 Step 2/3 手动安装，避免 pip 覆盖为 CUDA 版本。
  - `triton` / `triton-ascend`：标准 triton 不支持 aarch64，留到 Step 6 单独处理。
  - `arctic-inference`：x86 专用的推理加速库，aarch64 不可用。
  - `vllm` / `vllm-ascend`：避免循环依赖。
- `marker.evaluate({"extra": "audio"})`：vLLM 声明了 `audio` extra 相关的依赖，这里主动激活以支持多模态。
- **OpenCV 冲突**：`vllm` 和 `vllm-ascend` 对 `opencv-python-headless` 的版本约束不同，脚本选择保留 `vllm-ascend` 的版本（在 Ascend 环境下经过验证）。
- `modelscope`：模型下载工具，vLLM 的模型加载器会调用它从 ModelScope 拉取模型权重。


##### 2.3.1.3 安装triton：用 triton-ascend 替换标准 Triton

```bash
python3 -m pip --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 \
  uninstall -y triton || true

python3 -m pip --disable-pip-version-check --no-cache-dir --retries 20 --timeout 120 \
  install --only-binary=:all: \
  --index-url https://repo.huaweicloud.com/repository/pypi/simple \
  --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple \
  "triton-ascend==3.2.1"
```

**原理：**

- 标准 `triton` 是 OpenAI 开发的 GPU kernel 编译器，仅支持 x86_64 + CUDA，在 aarch64 上无 wheel。
- `triton-ascend` 是华为基于 Triton 接口规范为 Ascend NPU 实现的兼容层，提供相同的 Python API（`triton.jit`、`triton.language` 等），但后端编译为 Ascend 的 CANN 算子。
- 先 `uninstall triton` 防止两个包的文件冲突（它们共享 `triton/` 命名空间）。
- `--extra-index-url` 指向 triton-ascend 的专用源，因为该包发布在独立的 PyPI 镜像上。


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
print("aarch64 安装完成")
PY
```

**原理：**

- `source set_env.sh` 将 CANN 的 `LD_LIBRARY_PATH`、`PYTHONPATH`、`ASCEND_HOME_PATH` 等注入当前 shell，`torch_npu` 在 `import` 时会通过 `LD_LIBRARY_PATH` 查找 `libascendcl.so` 等运行时库。
- 版本校验确保没有因依赖解析导致某个包被意外升级/降级。`torch==2.9.0+cpu` 的 `+cpu` 后缀尤其重要——如果装成了 `2.9.0`（无后缀），说明可能拉到了带 CUDA 依赖的版本。

#### 2.3.2 启动服务

在 Ascend 设备上使用 vllm-ascend 提供在线服务时，可执行：

```bash
vllm serve /home/models/Qwen2.5-7B-w8a8 \
  --served-model-name "Qwen2.5-7B-w8a8" \
  --max-model-len 4096 \
  --quantization ascend
```

说明：

- `model` 路径 `/home/models/Qwen2.5-7B-w8a8` 即为 msModelSlim 输出的量化模型目录。
- `--quantization ascend`：指定使用适配 Ascend 的量化推理后端，加载由 msModelSlim 生成的权重。
- 其余参数（如 `--max-model-len`）可根据实际业务场景调整。

服务启动后，可以通过 HTTP 接口发起推理请求，例如：

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "Qwen2.5-7B-w8a8",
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
    model="/home/models/Qwen2.5-7B-w8a8",  # msModelSlim 量化输出目录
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

### 5.3 TensorBoard 端口被防火墙拦截时如何访问？

当服务器防火墙限制直接访问 TensorBoard 端口时，可使用 **VS Code 端口转发** 或 **SSH 本地端口转发**。这两种方式仅需 SSH 端口连通，无需额外开放 6006 端口。

#### 方法一：VS Code 端口转发（推荐）

若已使用 VS Code Remote-SSH 连接服务器，可通过图形化界面快速完成端口映射：

1. 中止上面启动的 TensorBoard 进程，改为在 VS Code 远程终端中启动 TensorBoard：

    ```bash
    tensorboard --logdir "${HOME}/graph_visualize_output" --bind_all
    ```

2. VS Code 通常会自动检测终端中的端口监听信息并在右下角弹出提示，直接点击链接即可访问；
3. 若没有弹出提示，也可以点击 VS Code 底部面板的 **“端口 (Ports)”** 选项卡，选择 **“转发端口”**，输入 `6006` 并确认；
4. 转发成功后，点击列表中生成的 **“本地地址”** 链接（如 `http://localhost:6006`），即可在本地浏览器中直接访问。

#### 方法二：SSH 命令行端口转发

若未使用 VS Code，可通过原生 SSH 命令建立隧道：

1. 在本地终端（Windows PowerShell / CMD / Linux / macOS）执行以下命令，按提示输入密码：

    ```bash
    ssh -L 6006:localhost:6006 your_username@192.168.1.1
    ```

    > 请将 `your_username` 和 `192.168.1.1` 替换为实际的用户名和服务器 IP，并保持该 SSH 会话处于连接状态。

2. 在本地浏览器中打开：

    ```text
    http://localhost:6006/
    ```


