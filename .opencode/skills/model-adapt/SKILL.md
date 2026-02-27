---
name: model-adapt
description: 
  帮助用户为msModelSlim量化工具创建基础的Transformers模型适配器(Model Adapter)。
  仅实现基础W8A8/W4A16量化功能，让新模型能够跑通量化流程。
  
  支持的模型类型：
  - LLM（Decoder-only语言模型）：Qwen、Llama、Mistral、DeepSeek等
  - VLM（视觉语言模型）：Qwen-VL、LLaVA等
  
  不支持的模型类型：
  - 多模态生成模型（图像/视频/语音生成）：Stable Diffusion、Flux、Wan等
  - Encoder-only模型：BERT等
  - 非transformers架构的模型
  
  使用场景：
  1. 用户需要将新的HuggingFace Transformers LLM/VLM模型接入msModelSlim
  2. 用户只需要基础量化功能（W8A8动态量化、W4A16权重量化）
  3. 不涉及SmoothQuant、QuaRot等高级算法
  
  触发条件：当用户询问以下任何内容时：
  - "如何为XXX模型创建适配器"
  - "模型适配器怎么写"
  - "接入新模型到msModelSlim"
  - "基础模型适配"
  - "W8A8量化适配器"
  - 任何与msModelSlim基础模型接入相关的需求
  
  注意：如果用户询问多模态生成模型（图像/视频/语音生成），必须告知需要专门的多模态适配器，本skill不适用。
---

# msModelSlim 基础模型适配器 Skill

## 模型类型支持声明

本Skill**仅支持**以下模型类型：

### ✅ 支持的模型

| 类型 | 示例 | 说明 |
|------|------|------|
| **LLM** | Qwen、Llama、Mistral、DeepSeek、ChatGLM、Baichuan | Decoder-only语言模型 |
| **VLM** | Qwen-VL、Qwen2.5-VL、LLaVA、InternVL | 视觉语言模型（仅LLM部分） |

### ❌ 不支持的模型

| 类型 | 示例 | 原因 |
|------|------|------|
| **图像生成** | Stable Diffusion、Flux、SD3、PixArt | 需要多模态生成适配器 |
| **视频生成** | Wan、CogVideoX、HunyuanVideo | 需要多模态生成适配器 |
| **语音生成** | AudioLDM、MusicGen、SpeechT5 | 需要多模态生成适配器 |
| **Encoder-only** | BERT、RoBERTa | 架构不同，需要专门适配 |
| **非transformers** | 自定义架构 | 必须使用transformers库 |

### 如何判断模型类型？

如果用户询问以下关键词，可能是多模态生成模型，**不能使用本skill**：
- 图像生成：Stable Diffusion、Flux、文生图
- 视频生成：Wan、CogVideoX、文生视频
- 语音生成：AudioLDM、TTS、语音合成

## 概述

本Skill指导用户创建基础的模型适配器，仅支持W8A8动态量化和W4A16权重量化。

### 核心概念

- **模型适配器(Model Adapter)**: 描述模型特性和行为，使量化算法能够正确作用于模型
- **TransformersModel**: 为HuggingFace Transformers模型提供通用实现的基类
- **接口**: 定义量化流程对模型的需求

## 快速开始

### 0. 先定位模型结构来源（必须先做）

在写适配器前，先找到模型真实的 `modeling` 实现，并准备一份 transformers 对照代码：

1. 打开模型目录下的 `config.json`，优先查看：
   - `model_type`
   - `architectures`
   - `auto_map`（尤其是 `AutoModelForCausalLM` / `AutoModel`）
2. 判断 `modeling` 代码来源：
   - **情况A：模型仓内自带代码**  
     如果 `auto_map` 指向类似 `modeling_xxx.XXXModel`，或仓库里有 `modeling_*.py`，说明结构实现在模型权重目录内。
   - **情况B：使用transformers内置实现**  
     如果没有自定义 `modeling_*.py`，通常走 transformers 官方实现。
3. 下载/查看 transformers 对应实现（作为适配器对照）：
   - 在 transformers 源码中找到与 `model_type` 对应的 `modeling_*.py`
   - 重点对照：`DecoderLayer` 路径、attention/MLP命名、forward入参与返回值
4. 基于上述结构再实现适配器（不要只靠模型名猜结构）。

### 1. 创建适配器文件

```bash
mkdir -p msmodelslim/model/<your_model>
touch msmodelslim/model/<your_model>/__init__.py
touch msmodelslim/model/<your_model>/model_adapter.py
```

### 2. 实现基础适配器类

按模型类型选择模板：
- **LLM模板**: [assets/model_adapter_template.py](assets/model_adapter_template.py)
- **VLM模板（多模态理解）**: [assets/vlm_model_adapter_template.py](assets/vlm_model_adapter_template.py)

基础适配器不需要继承 `ModelSlimPipelineInterfaceV0` 和 `AnalyzePipelineInterface`，只保留当前必需接口。

### 3. 注册模型

编辑 `config/config.ini`：

```ini
[ModelAdapter]
my_model = MyModel-7B, MyModel-13B

[ModelAdapterEntryPoints]
my_model = msmodelslim.model.my_model.model_adapter:MyModelAdapter
```

### 4. 重新安装

```bash
bash install.sh
```

## 必须实现的接口

### ModelSlimPipelineInterfaceV1

| 方法 | 用途 | 说明 |
|------|------|------|
| `handle_dataset` | 校准数据转换为模型输入 | 将文本列表转换为tokenized输入 |
| `init_model` | 加载模型到设备 | 加载模型到NPU/CPU |
| `generate_model_visit` | 模型分段访问 | **关键**: 定义量化器如何遍历模型层 |
| `generate_model_forward` | 模型前向分段 | **关键**: 定义如何分段执行前向传播 |
| `enable_kv_cache` | 启用/禁用KV Cache | 校准时通常禁用 |

### 核心方法详解

#### `generate_model_visit`

**作用**: 告诉量化器如何遍历模型的每一层，用于逐层插入量化模块。

```python
def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
    """
    遍历所有DecoderLayer，每个layer生成一个ProcessRequest
    
    ProcessRequest包含:
    - name: 层的名称，如 "model.layers.0"
    - module: 层的模块对象
    - args, kwargs: 前向传播的参数（通常为空或默认）
    """
    yield from generated_decoder_layer_visit_func(model)
```

**关键注意**:
- 必须按照模型前向传播的顺序yield
- 对于标准Decoder模型，就是layers.0, layers.1, ...的顺序
- 如果模型有特殊结构（如MTP），需要自定义遍历逻辑

#### `generate_model_forward`

**作用**: 告诉量化器如何分段执行模型前向传播，用于逐层校准。

```python
def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
    """
    分段执行前向传播
    
    流程:
    1. 捕获第一层输入
    2. 逐层yield ProcessRequest
    3. 将当前层输出作为下一层输入
    """
    yield from transformers_generated_forward_func(model, inputs)
```

**关键注意**:
- yield的顺序必须与`generate_model_visit`完全一致
- 正确处理hidden_states的传递
- 确保每层接收到的输入是正确的

#### 为什么这两个方法很重要？

1. **generate_model_visit**: 决定量化器"看到"哪些层
   - 如果漏yield某层，该层不会被量化
   - 如果顺序错误，量化模块会插入到错误位置

2. **generate_model_forward**: 决定校准数据如何流经模型
   - 如果输入传递错误，校准结果会错误
   - 如果顺序与visit不一致，会导致权重错乱

3. **一致性检查**: 
   - visit和forward必须遍历相同的层
   - 顺序必须完全一致
   - 这是适配器最容易出错的地方

## 工作流程

### 第一阶段：基础适配（必须完成）

1. **定位modeling来源**: 先读 `config.json`，判断结构定义在模型权重内还是transformers官方实现中
2. **获取结构对照**: 找到对应 `modeling_*.py`（仓内或transformers）并确认层级与命名
3. **确认模型类型**: 确保是支持的LLM或VLM
4. **选择模板**: 使用 `assets/model_adapter_template.py`
5. **填写模型信息**: 替换模板中的占位符
6. **验证层命名**: 确认模型的层命名与模板一致
7. **实现核心方法**: 重点实现`generate_model_visit`和`generate_model_forward`
8. **注册模型**: 在config.ini中注册

### 第二阶段：验证适配器（强烈建议）

**在添加高级算法之前，必须先验证基础适配器是否能跑通量化流程！**

使用 `model-adapt-verify` Skill 进行分步验证：

```bash
# Step 1: 生成测试模型
python -m model_adapt_verify.scripts.step1_generate_test_model \
    --model-path /path/to/your/model \
    --output-path /tmp/test_model

# Step 2: 执行全回退量化
python -m model_adapt_verify.scripts.step2_run_quantization \
    --model-path /tmp/test_model \
    --output-path /tmp/quantized_model \
    --model-type YourModelType

# Step 3: 验证权重一致性
python -m model_adapt_verify.scripts.step3_verify_weights \
    --original-path /tmp/test_model \
    --quantized-path /tmp/quantized_model
```

**如果验证失败**，检查：
- `generate_model_visit`是否正确yield所有层
- `generate_model_forward`的yield顺序是否与visit一致
- `handle_dataset`是否正确处理输入数据
- `init_model`是否正确加载模型

### 第三阶段：添加高级算法（验证通过后）

基础适配器验证通过后，再添加高级算法：
- **SmoothQuant**: 使用 `model-adapt-smoothquant` Skill
- **QuaRot**: 使用 `model-adapt-quarot` Skill

## 层命名对照

模板假设模型使用以下命名约定：

```
model.embed_tokens          # 词嵌入
model.norm                  # 最终归一化
lm_head                     # 输出头

model.layers.{i}            # 第i层DecoderLayer
  ├── input_layernorm       # 输入归一化
  ├── post_attention_layernorm  # 注意力后归一化
  ├── self_attn
  │   ├── q_proj            # Query投影
  │   ├── k_proj            # Key投影
  │   ├── v_proj            # Value投影
  │   └── o_proj            # 输出投影
  └── mlp
      ├── gate_proj         # 门控投影
      ├── up_proj           # 上投影
      └── down_proj         # 下投影
```

如果模型使用不同的命名，需要相应调整模板中的字符串。

## VLM模型适配注意事项

针对**多模态理解模型**（如 Qwen-VL / LLaVA 一类），建议按“视觉整体 + 文本逐层”实现：

1. **优先复用VLM基类**: 继承 `VLMBaseModelAdapter`，不要直接照搬纯LLM的 `TransformersModel` 模板。
2. **逐层加载策略**: `init_model` 先把 `text_config.num_hidden_layers` 临时设为1，仅初始化视觉模块和首层文本层；其余文本层在 `generate_decoder_layer` 中按需加载。
3. **visit/forward顺序一致**: `generate_model_visit` 和 `generate_model_forward` 都必须先处理 `model.visual`，再按相同顺序处理 `model.language_model.layers.{i}`。
4. **视觉-文本融合要对齐官方forward**: 图像特征写回 token embedding 的规则（图像token id、position_ids、attention mask）必须严格对齐目标模型 `modeling_*.py`。
5. **校准数据要求明确**: `handle_dataset` 要明确样本格式（通常 image+text），并在不满足时直接报错；不要默默降级为纯文本路径。
6. **仅适用于理解类VLM**: 图像/视频/语音生成模型（Diffusers/UNet/VAE）不适用此模板，应走多模态生成适配器。

## 示例

完整的基础适配器示例见：
- [assets/model_adapter_template.py](assets/model_adapter_template.py)（LLM）
- [assets/vlm_model_adapter_template.py](assets/vlm_model_adapter_template.py)（VLM）

## 故障排查

### 问题1: generate_model_visit和generate_model_forward不一致

**症状**: 量化后的权重与原始权重不一致

**解决**:
1. 确保两个方法遍历相同的层
2. 确保yield顺序完全一致
3. 使用`model-adapt-verify`分步验证

### 问题2: 某些层没有被量化

**症状**: 量化后模型某些层还是FP16

**解决**: 检查`generate_model_visit`是否漏掉了某些层

### 问题3: 校准阶段报错

**症状**: 量化过程中前向传播报错

**解决**: 检查`generate_model_forward`是否正确处理输入数据传递

## 多模态生成模型的处理

如果用户询问多模态生成模型（如Stable Diffusion、Flux、Wan等），**必须告知**：

> 多模态生成模型需要专门的多模态适配器设计，本skill仅适用于LLM和VLM。
> 
> 原因：
> 1. 多模态生成模型通常使用Diffusers库而非Transformers
> 2. 架构差异大（UNet、VAE、CLIP等组件）
> 3. 需要实现不同的接口（如MultimodalSDPipelineInterface）
> 
> 建议：参考现有的多模态生成适配器实现：
> - `msmodelslim/model/flux1/` - 图像生成
> - `msmodelslim/model/wan2_1/` - 视频生成
> - `msmodelslim/model/hunyuan_video/` - 视频生成
