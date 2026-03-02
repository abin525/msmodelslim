---
name: model-adapt-quarot
description: 
  为已有基础适配器的LLM/VLM模型添加QuaRot旋转量化算法支持。
  包含数学等价性分析、旋转方案设计、复杂情况（concat/split）处理。
  
  支持的模型类型：
  - LLM（Decoder-only语言模型）
  - VLM（视觉语言模型，仅LLM部分）
  
  不支持的模型类型：
  - 多模态生成模型（图像/视频/语音生成）
  - 非transformers架构的模型
  - 具有特殊非线性结构的模型
  
  前置要求：
  1. 已完成基础适配器（使用model-adapt skill）
  2. 已通过model-adapt-verify验证基础适配器
  3. 理解QuaRot数学原理和等价性分析
  4. 已安装modelslim (执行 `bash install.sh`)

  使用场景：
  1. 用户已有基础模型适配器，需要添加QuaRot支持
  2. 模型存在线性层输出concat或split的特殊结构
  3. 需要理解QuaRot数学原理并设计旋转方案
  
  触发条件：
  - "添加QuaRot支持"
  - "QuaRot适配"
  - "旋转量化"
  - "数学等价性"
  - "concat split 旋转"
  - 任何与QuaRot算法适配相关的需求
---

# QuaRot 旋转量化适配器扩展 Skill

## 模型类型支持声明

本Skill**仅支持**已验证的LLM和VLM基础适配器：

### ✅ 支持的模型
- **LLM**: Qwen、Llama、Mistral、DeepSeek等Decoder-only模型
- **VLM**: Qwen-VL、LLaVA等（包含视觉投影层旋转对齐）

### ❌ 不支持的模型
- **多模态生成模型**: 图像/视频/语音生成模型
- **具有特殊非线性结构的模型**: 如自定义激活、复杂分支结构
- **未验证的基础适配器**: 必须先通过model-adapt-verify验证

### 前置要求

使用本Skill前必须完成：
1. ✅ 基础模型适配器（使用 `model-adapt` Skill创建）
2. ✅ **通过model-adapt-verify验证**（非常重要！）
3. ✅ 模型能通过基础W8A8量化
4. ✅ 理解QuaRot数学原理

## 核心原理

### 什么是QuaRot？

QuaRot通过**Hadamard旋转**将激活值的离群值分散到所有通道，使激活值分布更适合量化。

### 数学等价性

旋转操作在数学上保持前向传播的等价性：

```
Y = X · W
Y' = (X · Q) · (Q^T · W) = X · (Q · Q^T) · W = X · W = Y
```

其中Q是正交矩阵（Hadamard矩阵），满足 Q · Q^T = I

### 左右旋转

- **右旋转** (Right Rotation): 应用于输入通道
  - 权重: W' = W · Q^T
  - 激活: X' = X · Q

- **左旋转** (Left Rotation): 应用于输出通道
  - 权重: W' = Q · W
  - 激活: X' = Q^T · X

## 实现流程

### Step 1: 等价性分析

在实现旋转前，必须**确认模型结构是否适合旋转**：

#### 1.0 模型结构分析

Agent 需要自行分析模型结构，可以通过以下方式：
1. **查阅代码**：阅读模型源码（如 `modeling_xxx.py`），关注 `forward` 函数中的数据流向。
2. **打印结构**：在 Python 环境中加载模型并打印 `print(model)`，观察 Linear 层和 Norm 层的层级关系。
3. **检查配置**：查阅 `config.json` 了解 hidden_size, num_attention_heads 等关键参数。
4. **权重映射**：查阅 `model.safetensors.index.json` 了解权重名称分布。

#### 1.1 识别关键路径

绘制模型的计算图，标记：
- 线性层 (Linear)
- 归一化层 (LayerNorm/RMSNorm)
- 激活函数 (GELU/SiLU等)
- 特殊操作 (concat, split, reshape)

#### 1.2 检查全图连接关系

必须检查模型所有连接关系，特别是多模态融合点：
- **视觉特征汇入点**：确认视觉特征是在哪里汇入LLM主干的（通常是add或concat）。
- **一致性检查**：确保所有汇入同一残差流的分支（Text Embedding, Visual Projector等）都进行了相同的旋转变换。
- **等价性验证**：确保模型经过旋转后，输出特征与原模型保持一致（通常是 Output_rot = Output_orig * R）。

#### 1.3 检查等价性条件

对于每个线性层，检查：

| 情况 | 是否可旋转 | 处理方式 |
|------|-----------|---------|
| 普通Linear (Y=XW) | ✓ | 标准左右旋转 |
| Linear + LayerNorm | ✓ | LayerNorm fuse后旋转 |
| Linear + 激活函数 | ✓ | 在激活前旋转 |
| concat输入 (Y=[X1,X2]W) | ✓ | block_diag旋转矩阵 |
| split输出 (Y1,Y2=XW) | ✓ | 分段旋转矩阵 |
| 非线性reshape | ✗ | 需特殊处理或跳过 |

### Step 2: 设计旋转方案

#### 2.1 确定旋转对

使用RotatePair定义旋转关系：

```python
RotatePair(
    left_rot={"output_linear": rot_matrix},
    right_rot={"input_linear": rot_matrix}
)
```

#### 2.2 处理特殊结构

**情况1: Concat输入**

```python
# Z = concat(X, Y) @ W
# 旋转后: Z = concat(X@Q, Y@Q) @ (Q^T @ W)
# 使用block_diag
right_rot["linear"] = torch.block_diag(rot, rot)
```

**情况2: Split输出**

```python
# K, V = split(X @ W)
# 分段旋转：key用identity，value用rot_uv
left_rot["kv_b_proj"] = [
    torch.eye(key_dim),
    rot_uv
]
```

**情况3: VLM视觉投影 (离线旋转)**

参考 `qwen3_vl` 模型适配器，VLM模型中视觉特征通过投影层（Projector/Adapter）汇入LLM。
如果LLM的Text Embedding进行了旋转（通常是Right Rotation），视觉投影层的输出也必须旋转到相同的空间，以保证加法/拼接的一致性。

```python
# 1. Text Embedding通常做Right Rotation (W_new = W @ R^T) -> 输出 x @ W^T @ R
right_rot["model.embed_tokens"] = rot

# 2. 视觉投影层 (Linear) 需要做Left Rotation (W_new = R @ W) -> 输出 x @ W^T @ R
# 这样视觉特征和文本特征都在同一个旋转空间内
left_rot["visual.merger.linear_fc2"] = rot

# 3. 如果有DeepStack等额外注入点，也需同样处理
for i in range(num_deepstack_layers):
    left_rot[f"visual.deepstack_merger_list.{i}.linear_fc2"] = rot
```

## 需要实现的接口

### QuaRotInterface

| 方法 | 用途 | 复杂度 |
|------|------|--------|
| `get_ln_fuse_map` | LayerNorm融合映射 | 中 |
| `get_bake_names` | 烘焙权重名称 | 低 |
| `get_rotate_map` | 旋转映射配置 | 高 |

## 实现步骤

### 步骤1: 继承QuaRotInterface

```python
from msmodelslim.model.interface_hub import QuaRotInterface

class MyModelAdapter(TransformersModel,
                     ModelSlimPipelineInterfaceV1,
                     QuaRotInterface):
    pass
```

### 步骤2: 实现get_ln_fuse_map

```python
def get_ln_fuse_map(self):
    ln_linear_map = {}
    for layer_idx in range(self.config.num_hidden_layers):
        ln_linear_map[f"layers.{layer_idx}.input_layernorm"] = [
            f"layers.{layer_idx}.self_attn.q_proj",
            f"layers.{layer_idx}.self_attn.k_proj",
            f"layers.{layer_idx}.self_attn.v_proj",
        ]
        ln_linear_map[f"layers.{layer_idx}.post_attention_layernorm"] = [
            f"layers.{layer_idx}.mlp.gate_proj",
            f"layers.{layer_idx}.mlp.up_proj",
        ]
    ln_linear_map["model.norm"] = ["lm_head"]
    return {}, ln_linear_map
```

### 步骤3: 实现get_rotate_map

参考 [references/rotate_map_example.py](references/rotate_map_example.py)

### 步骤4: 实现get_bake_names

```python
def get_bake_names(self):
    return [], []
```

### 步骤5: 测试QuaRot

#### 5.1 配置 spec

```yaml
apiversion: modelslim_v1
spec:
  process:
    - type: "quarot"
      block_size: 128
      include: ["*"]
    - type: "linear_quant"
      qconfig:
        act:
          scope: "per_token"
          dtype: "int8"
        weight:
          scope: "per_channel"
          dtype: "int8"
```

#### 5.2 运行验证

**重要：在运行验证脚本前，必须重新安装 modelslim 以使代码修改生效：**

```bash
bash install.sh
```

请编写一个 Python 脚本来验证 QuaRot 适配是否成功。验证流程如下：

1.  **加载模型**：使用 `ModelSlimAdapter` 加载待验证的模型。
2.  **准备配置**：定义量化配置 YAML，必须包含 `quarot`（旋转）和 `linear_quant`（线性量化）两个步骤。
3.  **准备数据**：构造少量的校准数据（如几条简单的文本），用于驱动量化流程。
4.  **执行量化**：初始化 `Pipeline` 并运行，传入模型和校准数据。
5.  **保存权重**：调用 `model.save_pretrained` 保存量化后的模型。

**验证标准**：脚本能够正常运行无报错，并且在输出目录成功生成了量化后的权重文件（`.safetensors` 或 `.bin`），即视为适配成功。

## 参考示例

- [references/basic_example.py](references/basic_example.py) - 标准Decoder架构
- [references/concat_split_example.py](references/concat_split_example.py) - Concat/Split处理
- [references/deepseek_quarot_example.py](references/deepseek_quarot_example.py) - DeepSeek V3 MLA架构

## 常见问题

### Q: 如何选择block_size？

A: 默认128，必须是head_dim的约数。

### Q: 旋转后精度反而下降？

A: 检查左右旋转是否搞反，concat/split是否正确处理。

### Q: 多模态生成模型能用吗？

A: **不能**。QuaRot需要严格的数学等价性，多模态生成模型的复杂结构难以保证等价性。
