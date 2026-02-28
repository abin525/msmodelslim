---
name: model-adapt
description: 
  为 msModelSlim 创建基础 Transformers 模型适配器（Model Adapter）。
  目标是让 LLM/VLM 跑通基础量化流程（W8A8/W4A16），不包含 SmoothQuant、QuaRot 等高级算法。
  适用：Decoder-only LLM、理解类 VLM（仅 LLM/text 部分）。
  不适用：多模态生成模型（图像/视频/语音生成）、Encoder-only、非 Transformers 架构。
---

# msModelSlim 基础模型适配 Skill

## 适用范围

- 支持：Decoder-only LLM、理解类 VLM（只处理文本/LLM 主干）
- 不支持：多模态生成（如 Stable Diffusion/Flux/Wan）、Encoder-only、非 Transformers
- 目标：先跑通基础量化流程（W8A8/W4A16）

如果用户是图像/视频/语音生成模型需求，直接说明本 Skill 不适用。

## 使用 ModelScope 下载模型

建议使用 `modelscope download` 仅下载非权重文件（与 `model-adapt-verify` 一致）。

当只需要配置与分词器文件、希望跳过大体积权重时，可使用如下示例：

```bash
modelscope download \
  --model <organization>/<model_name> \
  --local_dir ./models/<model_name>-meta \
  --exclude '*.safetensors'
```

常用说明：
- `--local_dir`：指定本地目录，后续可直接用于 `--model-path`
- `--exclude '*.safetensors'`：排除 safetensors 权重，仅保留非权重文件

## 最小工作流（推荐）

1. **确认模型结构来源**
   - 读取 `config.json` 的 `model_type`、`architectures`、`auto_map`
   - 确定结构来自模型仓内 `modeling_*.py` 还是 transformers 官方实现
2. **定位并阅读模型实现（必须）**
   - 如果 `auto_map` 指向自定义实现（如 `modeling_xxx.XXXForCausalLM`），优先阅读模型目录中的 `modeling_*.py`
   - 如果使用 transformers 官方实现，通常在：
     - 源码路径：`transformers/src/transformers/models/<model_type>/modeling_<model_type>.py`
     - 导入路径：`transformers.models.<model_type>.modeling_<model_type>`
   - 重点阅读：DecoderLayer 定义、attention/MLP 命名、`forward` 入参与返回值
   - 对 MoE 模型额外检查：`experts` 权重是否为 3D packed 结构（如 `experts.gate_up_proj` / `experts.down_proj`）
3. **从模板创建适配器**
   - LLM: `assets/model_adapter_template.py`
   - VLM: `assets/vlm_model_adapter_template.py`
   - 在 `msmodelslim/model/<model_type>/` 下创建适配器目录，并确保包含 `__init__.py`
4. **实现并检查 5 个必需接口**
   - `handle_dataset`
   - `init_model`
   - `generate_model_visit`
   - `generate_model_forward`
   - `enable_kv_cache`
5. **注册并安装**
   - 在 `config/config.ini` 注册模型与入口
   - 执行 `bash install.sh`
6. **先做基础验证，再做高级算法**
   - 用 `model-adapt-verify` 跑三步验证
   - 通过后再接入 SmoothQuant/QuaRot

## 适配器目录结构（建议）

一个模型适配器目录通常至少包含以下文件：

```text
msmodelslim/model/<model_type>/
├── __init__.py
├── model_adapter.py
└── model.py
```

- `__init__.py`：必须存在，保证目录可作为 Python 包被导入
- `model_adapter.py`：适配器入口与 5 个必需接口实现
- `model.py`：模型结构相关实现（如分层访问/前向辅助逻辑）

如果该模型已有其他依赖文件（如 `utils.py`、`configuration_*.py`），按实际需要补充，但不要省略 `__init__.py`。

## 关键实现原则

### 1) `generate_model_visit` 与 `generate_model_forward` 必须严格一致

- 遍历层集合一致
- 顺序一致
- 分层输入输出传递一致

这是最容易出错、也最影响量化正确性的部分。

### 2) 不要靠模型名猜结构

必须以真实 `modeling` 代码为准，确认层路径、命名和 forward 行为后再写适配器。

### 3) VLM 只走“视觉整体 + 文本逐层”

- 优先复用 VLM 基类
- visit/forward 中视觉模块与文本层顺序保持一致
- 图文融合逻辑需对齐目标模型官方 forward

### 4) MoE 融合结构优先按“unpack 后纯线性层”适配

很多新模型的 MoE 使用融合/打包权重（常见为 3D 张量），而量化与逐层处理通常更适合 `nn.Linear` 形式的专家实现。

实现要求：
- 先判断原始实现是否为 3D packed experts（不要假设所有 MoE 都一样）
- 若是 packed 结构，不仅要在加载时 unpack，还要实现对应的 MoE 拆分 module
- unpack 后专家应落到纯线性层（`gate_proj` / `up_proj` / `down_proj`），避免后续流程直接依赖 3D 权重
- 推荐结构：`moe_utils.py` 提供拆分后的 MoE module，`model_adapter.py` 负责权重 unpack 与模块替换

可参考 `qwen3_5` 的实现思路（`moe_utils.py`、`modeling_qwen3_5_mtp.py`）：先识别 packed 权重，再拆分为逐 expert 线性层。

示例代码不要直接写在本 `SKILL.md`，请读取：
- `references/moe_unpacked_module_example.py`（MoE 拆分 module 示例）
- `references/moe_unpacked_adapter_example.py`（适配器 unpack + 模块替换示例）

注意：不同模型的 packed 维度布局可能不同，必须以原始 `modeling` 实现和真实权重 shape 为准，必要时做转置或键名映射。

## 注册示例

```ini
[ModelAdapter]
my_model = MyModel-7B, MyModel-13B

[ModelAdapterEntryPoints]
my_model = msmodelslim.model.my_model.model_adapter:MyModelAdapter
```

## 验证命令（必须执行）

```bash
# 1) 生成测试模型
python scripts/step1_generate_test_model.py \
  --model-path /path/to/your/model \
  --output-path /tmp/test_model

# 2) 全回退量化
python scripts/step2_run_quantization.py \
  --model-path /tmp/test_model \
  --output-path /tmp/quantized_model \
  --model-type YourModelType

# 3) 权重一致性验证
python scripts/step3_verify_weights.py \
  --original-path /tmp/test_model \
  --quantized-path /tmp/quantized_model
```

## 快速排错

- **权重不一致**：优先检查 visit/forward 是否同层同序
- **某些层未量化**：检查 `generate_model_visit` 是否漏层
- **校准阶段报错**：检查 `handle_dataset` 和分层输入传递

## 参考文件

- `assets/model_adapter_template.py`（LLM 模板）
- `assets/vlm_model_adapter_template.py`（VLM 模板）
- `references/moe_unpacked_module_example.py`（MoE 拆分 module 示例）
- `references/moe_unpacked_adapter_example.py`（适配器 unpack 示例）
- `../model-adapt-verify/SKILL.md`（分步验证说明）
