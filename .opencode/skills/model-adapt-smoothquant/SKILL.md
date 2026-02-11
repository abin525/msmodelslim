---
name: model-adapt-smoothquant
description: 
  为已有基础适配器的LLM/VLM模型添加SmoothQuant离群值抑制算法支持。
  需要配合基础model-adapt skill使用，在基础适配器上扩展SmoothQuant接口。
  
  支持的模型类型：
  - LLM（Decoder-only语言模型）
  - VLM（视觉语言模型，仅LLM部分）
  
  不支持的模型类型：
  - 多模态生成模型（图像/视频/语音生成）
  - 非transformers架构的模型
  
  前置要求：
  1. 已完成基础适配器（使用model-adapt skill）
  2. 已通过model-adapt-verify验证基础适配器
  
  使用场景：
  1. 用户已有基础模型适配器，需要添加SmoothQuant支持
  2. 模型W8A8量化精度不足，需要使用SmoothQuant抑制离群值
  
  触发条件：
  - "添加SmoothQuant支持"
  - "SmoothQuant适配"
  - "离群值抑制"
  - 任何与SmoothQuant算法适配相关的需求
---

# SmoothQuant 模型适配器扩展 Skill

## 模型类型支持声明

本Skill**仅支持**已验证的LLM和VLM基础适配器：

### ✅ 支持的模型
- **LLM**: Qwen、Llama、Mistral、DeepSeek等Decoder-only模型
- **VLM**: Qwen-VL、LLaVA等（仅LLM部分）

### ❌ 不支持的模型
- **多模态生成模型**: 图像/视频/语音生成模型
- **未验证的基础适配器**: 必须先通过model-adapt-verify验证

### 前置要求

使用本Skill前必须完成：
1. ✅ 基础模型适配器（使用 `model-adapt` Skill创建）
2. ✅ **通过model-adapt-verify验证**（非常重要！）
3. ✅ 模型能通过基础W8A8量化

## 概述

SmoothQuant是一种离群值抑制算法，通过将激活值的离群值迁移到权重，使激活值更易于量化。

## 需要实现的接口

### SmoothQuantInterface

| 方法 | 用途 | 复杂度 |
|------|------|--------|
| `get_adapter_config_for_subgraph` | 定义子图映射配置 | 高 |
| `get_layer_wise_norm_liner_pair` | 层内Norm-Linear对 | 中 |
| `get_layer_wise_ov_pair` | 层内OV对 | 低 |
| `get_layer_wise_up_down_pair` | 层内Up-Down对 | 低 |

### 相关接口（可选）

- `IterSmoothInterface`: 迭代SmoothQuant
- `FlexSmoothQuantInterface`: 灵活SmoothQuant

## 子图映射类型

SmoothQuant定义了三种映射关系：

### 1. Norm-Linear 映射

将LayerNorm的输出迁移到后续Linear层的权重。

```python
AdapterConfig(
    subgraph_type="norm-linear",
    mapping=MappingConfig(
        source="model.layers.{i}.input_layernorm",
        targets=[
            "model.layers.{i}.self_attn.q_proj",
            "model.layers.{i}.self_attn.k_proj",
            "model.layers.{i}.self_attn.v_proj"
        ]
    )
)
```

**典型配置**:
- `input_layernorm` → `self_attn.{q,k,v}_proj`
- `post_attention_layernorm` → `mlp.{gate,up}_proj`

### 2. OV 映射

将Value投影的离群值迁移到输出投影。

```python
AdapterConfig(
    subgraph_type="ov",
    mapping=MappingConfig(
        source="model.layers.{i}.self_attn.v_proj",
        targets=["model.layers.{i}.self_attn.o_proj"]
    ),
    extra_config={'group_method': 'max'}
)
```

### 3. Up-Down 映射

将MLP上投影的离群值迁移到下投影。

```python
AdapterConfig(
    subgraph_type="up-down",
    mapping=MappingConfig(
        source="model.layers.{i}.mlp.up_proj",
        targets=["model.layers.{i}.mlp.down_proj"]
    )
)
```

## 实现步骤

### 步骤1: 继承SmoothQuantInterface

```python
from msmodelslim.model.interface_hub import SmoothQuantInterface

class MyModelAdapter(TransformersModel,
                     ModelSlimPipelineInterfaceV1,
                     SmoothQuantInterface):
    pass
```

### 步骤2: 实现get_adapter_config_for_subgraph

参考 [references/adapter_config_example.py](references/adapter_config_example.py)

### 步骤3: 实现层内对方法

```python
def get_layer_wise_norm_liner_pair(self, decoder_module):
    return {
        decoder_module.input_layernorm: [
            decoder_module.self_attn.q_proj,
            decoder_module.self_attn.k_proj,
            decoder_module.self_attn.v_proj,
        ],
        decoder_module.post_attention_layernorm: [
            decoder_module.mlp.gate_proj,
            decoder_module.mlp.up_proj,
        ]
    }

def get_layer_wise_ov_pair(self, decoder_module):
    return {
        decoder_module.self_attn.o_proj: decoder_module.self_attn.v_proj
    }

def get_layer_wise_up_down_pair(self, decoder_module):
    return {
        decoder_module.mlp.up_proj: decoder_module.mlp.down_proj
    }
```

### 步骤4: 测试SmoothQuant

使用YAML配置启用SmoothQuant：

```yaml
apiversion: modelslim_v1
spec:
  process:
    - type: "smooth_quant"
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

## 完整示例

参考 [references/complete_example.py](references/complete_example.py)

## 常见问题

### Q: 如何确定映射配置正确？

A: 检查模型结构，确保：
1. `source`和`targets`的模块名称正确
2. Norm-Linear对的前向传播顺序正确
3. OV对的V在O之前计算

### Q: SmoothQuant后精度仍不足？

A: 尝试：
1. 调整`extra_config`中的`group_method`
2. 使用`IterSmoothInterface`迭代优化
3. 使用`FlexSmoothQuantInterface`灵活配置

### Q: 层内对方法与adapter_config的区别？

A: 
- `adapter_config`: 用于全局子图分析，基于模块名称字符串
- `layer_wise_*_pair`: 用于层内处理，直接操作模块对象

### Q: 多模态生成模型能用吗？

A: **不能**。本Skill仅适用于LLM和VLM的基础适配器扩展。多模态生成模型需要专门设计。
