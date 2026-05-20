# 测试用例贡献指南

## 简介

本文档面向需要为 msModelSlim 编写和提交测试用例的开发者。

良好的测试覆盖是保障 msModelSlim 质量的关键。本指南将帮助您了解测试用例的组织结构、编写规范以及提交流程，确保您提交的测试用例能够被正确执行和验收。

## 环境要求

### 操作系统

msModelSlim 的单元测试目前仅支持 **Linux** 系统，不支持 Windows 或 macOS。请确保您在 Linux 环境下运行测试。

### Python版本要求

msModelSlim 推荐使用 Python 3.10 环境进行测试，建议使用 conda 创建独立的虚拟环境：

```bash
# 创建Python 3.10环境
conda create -n ut_py310 python=3.10
conda activate ut_py310

# 确认Python版本
python --version  # 应显示 Python 3.10.x
```

### 必需依赖

运行单元测试需要安装以下依赖包：

```bash
pip install pytest
pip install coverage
pip install torch==2.1.0
pip install easydict==1.13
pip install einops
pip install "pydantic>=2.10.1"
pip install wcmatch
pip install scipy
pip install pygtrie
pip install accelerate
pip install requests
pip install pyyaml
pip install numpy==1.26.4
pip install transformers==4.51.0
```

> [!Note] 说明
>
> numpy 建议使用 1.26.4 版本以避免与 torch 2.1.0 产生兼容性问题。

## 测试目录结构

msModelSlim 的测试用例位于项目根目录的 [`test/`](https://gitcode.com/Ascend/msmodelslim/tree/master/test) 目录下，采用以下组织结构：

```text
test/
├── cases/                  # 单元测试用例目录
│   ├── app/                # 应用层测试
│   ├── core/               # 核心功能测试
│   ├── ir/                 # 中间表示层测试
│   ├── infra/              # 基础设施测试
│   ├── processor/          # 处理器测试
│   ├── utils/              # 工具类测试
│   ├── model/              # 模型适配器测试
│   ├── pytorch/            # PyTorch相关测试
│   ├── onnx/               # ONNX相关测试
│   ├── mindspore/          # MindSpore相关测试
│   └── common/             # 公共组件测试
└── run_ut.sh               # 单元测试执行脚本
```

## 单元测试执行

### 执行用例

使用项目根目录下的 `test/run_ut.sh` 脚本执行单元测试，测试 modelslim_v1 相关模块（app、core、ir、infra、processor、utils），使用 `--modelslim_v1` 参数：

```bash
cd test
bash run_ut.sh --modelslim_v1
```

该参数适用于仅涉及核心量化框架的测试场景，可以显著减少测试执行时间。

### 查看帮助信息

```bash
bash run_ut.sh --help
```

### 典型测试输出

modelslim_v1 测试模块的典型测试结果：

```text
app:     2 failed, 55 passed
core:    19 failed, 373 passed, 14 skipped
ir:      2 failed, 71 passed
infra:   156 passed
processor: 648 passed, 5 skipped
utils:   565 passed
```

## Pull Request 提交

提交测试用例时，请遵循以下规范：

1. **PR标题**：使用 `[Test]` 前缀，例如：`[Test] Add W8A8 quantization test for Qwen3 model`。

2. **目录结构**：测试用例目录结构清晰，遵循上述命名规范。

3. **文档更新**：如测试用例涉及新功能，建议同步更新相关文档。

4. **自测验证**：提交前在本地执行测试，确保测试用例可正常运行。

5. **覆盖率要求**：测试用例需要满足覆盖率要求，要求如下：

| 类别 | 覆盖率 |
| --- | --- |
| 行覆盖率 | 80.0% |
| 分支覆盖率 | 60.0% |

参考完整提交流程请查阅：[Contributing指南 - 构建与测试](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/appendix/CONTRIBUTING/#%E6%9E%84%E5%BB%BA%E4%B8%8E%E6%B5%8B%E8%AF%95)
