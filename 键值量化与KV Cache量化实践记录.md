# 键值量化与 KV Cache 量化实践记录

## 一、实践目的

本次实践主要熟悉 MindStudio-ModelSlim 的量化工具链，比较 W8A8 与 W8A8C8 配置的区别，并完成 `weight_compression` 组件的编译，为后续模型量化与推理测试做好准备。

## 二、实践环境

- 远程环境：HidevLab
- 开发工具：VS Code
- 项目目录：`/workspace/MindStudio-ModelSlim`
- CANN 路径：`/usr/local/Ascend/ascend-toolkit/latest`

## 三、实践过程

### 1. 连接远程开发环境

在 VS Code 的远程开发环境管理插件中找到运行中的 HidevLab 设备，选择“打开远程窗口”。随后通过以下命令确认已进入远程机器：

```bash
hostname
pwd
ls /workspace
```

能够正常查看远程主机名和 `/workspace` 目录，说明连接成功。

### 2. 检查模型文件

先查看课程提供的模型资源目录，再查找模型配置和权重文件：

```bash
ls -lah /workspace/shared_assets/GeekCamp/Toolchain/Other/jiankunlin
find /workspace/shared_assets/GeekCamp/Toolchain/Other/jiankunlin -maxdepth 4 -name config.json
find 模型实际目录 -maxdepth 1 -name "*.safetensors"
du -sh 模型实际目录
```

通过确认 `config.json`、分词器文件和 `.safetensors` 权重文件，可以判断模型资源是否完整。

### 3. 查找并对比量化配置

在 `/workspace` 下查找 W8A8 和 W8A8C8 配置文件：

```bash
find /workspace -type f \
  \( -name "qwen3-32b-dense-w8a8.yaml" \
  -o -name "qwen3-32b-dense-w8a8c8.yaml" \) 2>/dev/null
```

保存文件路径并进行比较：

```bash
W8A8=$(find /workspace -type f -name "qwen3-32b-dense-w8a8.yaml" 2>/dev/null | head -n 1)
W8A8C8=$(find /workspace -type f -name "qwen3-32b-dense-w8a8c8.yaml" 2>/dev/null | head -n 1)

diff -u "$W8A8" "$W8A8C8"
grep -n "dynamic_cache" "$W8A8" "$W8A8C8"
```

对比发现，W8A8 用于权重和激活值的 8 bit 量化；W8A8C8 在此基础上增加了 `dynamic_cache`，即对 KV Cache 进行 8 bit 量化。它可以降低长上下文、大 Batch Size 和高并发推理时的显存占用。

### 4. 确认 msModelSlim 源码位置

教程中的 `${python_envs}` 需要替换为当前环境的实际路径。通过以下命令查看模块位置：

```bash
python -c "import msmodelslim; print(msmodelslim.__file__)"
```

输出表明当前环境直接使用 `/workspace/MindStudio-ModelSlim` 下的源码，因此进入实际编译目录：

```bash
cd /workspace/MindStudio-ModelSlim/msmodelslim/pytorch/weight_compression/compress_graph/
pwd
ls -lah
```

### 5. 确认 CANN 安装路径

检查 CANN Toolkit 路径及其软链接：

```bash
ls -ld /usr/local/Ascend/ascend-toolkit/latest
readlink -f /usr/local/Ascend/ascend-toolkit/latest
```

确认 `latest` 指向 `/usr/local/Ascend/cann`，可以用于后续编译。

### 6. 编译 weight_compression 组件

确认 `build.sh` 存在后执行编译，并将输出保存到日志：

```bash
cd /workspace/MindStudio-ModelSlim/msmodelslim/pytorch/weight_compression/compress_graph/
ls -l build.sh
bash build.sh /usr/local/Ascend/ascend-toolkit/latest 2>&1 | tee build.log
```

编译中出现了部分 CANN 头文件即将废弃的 `warning`。这些警告不代表编译失败，可通过以下方式进一步检查：

```bash
grep -nEi "error:|fatal error:|undefined reference|failed" build.log
echo $?
find . -maxdepth 3 -type f \( -name "*.so" -o -perm -111 \) -ls
```

结合命令返回码、日志内容和生成文件，最终确认组件编译成功。

## 四、实践结果

- 成功连接 HidevLab 远程开发环境；
- 确认了模型配置、分词器和权重文件；
- 找到并对比了 W8A8 与 W8A8C8 配置；
- 确认 W8A8C8 增加了 `dynamic_cache`；
- 确认了 msModelSlim 源码位置和 CANN 安装路径；
- 成功编译 `weight_compression` 组件；
- 学会结合返回码、日志和生成文件判断编译结果。
![实践截图1](docs/assets/Weixin%20Image_20260717145338_15_7141.png)

![实践截图2](docs/assets/Weixin%20Image_20260717150115_76_7.png)

![实践截图3](docs/assets/Weixin%20Image_20260717150122_77_7.png)

## 五、问题与解决方法

### 1. 登录插件后没有真正进入远程环境

在资源环境中选择运行中的设备并打开远程窗口，再使用 `hostname`、`pwd` 和 `ls /workspace` 验证。

### 2. 不清楚 `${python_envs}` 的实际值

通过 `python -c "import msmodelslim; print(msmodelslim.__file__)"` 定位模块，确认当前环境使用项目源码而非 `site-packages` 中的安装版本。

### 3. 不清楚 `${install_path}` 的实际值

通过 `ls -ld` 和 `readlink -f` 确认 CANN Toolkit 位于 `/usr/local/Ascend/ascend-toolkit/latest`，并了解其软链接关系。

### 4. 编译时出现大量 warning

等待编译结束后，结合返回码、错误关键词和生成文件进行判断。最终确认这些提示是接口废弃警告，不影响本次编译。

## 六、实践感想

通过本次键值量化与 KV Cache 量化实践，我对大模型量化流程有了更直观的认识。实际操作中，我完成了远程开发环境连接、模型文件检查、配置文件对比、CANN 安装路径确认以及 `weight_compression` 组件编译。通过比较 W8A8 和 W8A8C8 配置，我了解到 W8A8C8 在权重和激活量化的基础上增加了 `dynamic_cache`，用于降低长上下文和高并发推理时 KV Cache 的显存占用。

本次实践中最重要的收获不仅是完成编译，也是在遇到路径不明确和编译警告时，学会通过 `find`、`ls`、软链接检查和日志分析定位问题。我也认识到，编译过程中出现 `warning` 不一定代表失败，需要结合返回码和最终生成结果进行判断。整个过程增强了我对昇腾 CANN、msModelSlim 工具链以及大模型量化部署流程的理解，也提高了我独立排查环境和编译问题的能力。

后续可以继续进行 W8A8 和 W8A8C8 模型的实际量化与推理测试，并比较两种方案在显存占用、推理速度和输出效果方面的差异。
