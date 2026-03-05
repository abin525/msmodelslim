# 一键量化生成结果

## 简介

本文档详细介绍一键量化功能生成的输出文件结构，帮助用户理解量化结果的组织方式以及各个文件的作用。

> **提示**：关于量化模式命名规范和支持的量化模式列表，请参考 [大模型支持矩阵](../model_support/foundation_model_support_matrix.md)。

## 生成文件概述

执行一键量化命令后，会在指定的 `save_path` 目录下生成以下文件：

```bash
├── config.json                          # 原始模型配置文件
├── generation_config.json               # 原始生成配置文件
├── quant_model_description.json         # 量化权重描述文件
├── quant_model_weight_w8a8.safetensors  # 量化权重文件（若权重较大可能分片，通过 index.json 索引）
├── tokenizer_config.json                # 原始分词器配置文件
├── tokenizer.json                        # 原始分词器词汇表
├── {model_type}_best_practice.yaml    # 量化配置协议
└── vocab.json                            # 原始词汇映射文件（部分模型）
```

### 文件说明

| 文件名 | 说明 |
|--------|------|
| `config.json` | 原始模型的配置文件，包含模型架构、层数、隐藏维度等关键参数 |
| `generation_config.json` | 原始模型的生成配置文件，包含采样策略、最大生成长度等推理相关参数 |
| `quant_model_description.json` | **量化权重描述文件**，记录每个权重张量的量化类型和元数据 |
| `quant_model_weight_w8a8.safetensors` | **量化权重文件**，包含实际存储的量化后的模型权重数据（若权重较大可能分片保存为多个文件，通过 `model.safetensors.index.json` 索引） |
| `tokenizer_config.json` | 原始分词器的配置文件，包含特殊 token、词表大小等信息 |
| `tokenizer.json` | 原始分词器的词汇表文件，定义 token 与 ID 的映射关系 |
| `{model_type}_best_practice.yaml` | **量化配置协议文件**，记录本次量化所使用的完整配置信息，参考[量化配置协议详解](usage.md#量化配置协议详解) |
| `vocab.json` | 原始词汇映射文件，部分模型（如 GPT 风格模型）会包含此文件 |

> **注意**：文件名中的 `w8a8` 表示量化类型（权重8bit，激活8bit），实际名称取决于用户选择的量化类型，如 `w4a8`、`w8a16` 等。

## quant_model_description.json 详解

`quant_model_description.json` 是量化权重描述文件，它记录了模型中每个权重张量的量化类型和相关元数据信息，是推理框架加载量化模型的重要依据。

### 文件结构示例

```json
{
  "model_quant_type": "W8A8",
  "version": "1.0.0",
  "group_size": 128,
  "kv_quant_type": "KV8",
  "model.layers.0.self_attn.qkv_proj.weight": "W8A8",
  "model.layers.0.self_attn.o_proj.weight": "W8A8",
  "model.layers.0.mlp.gate_proj.weight": "W8A8",
  "model.layers.0.mlp.up_proj.weight": "W8A8",
  "model.layers.0.mlp.down_proj.weight": "W8A8"
}
```

### 字段类型说明

#### 1. 全局元数据字段

| 字段名 | 类型 | 说明 |
|--------|------|------|
| `model_quant_type` | `string` | 模型整体的量化类型，标识模型采用的量化方案 |
| `version` | `string` | 量化工具版本号，格式为 `x.x.x` |
| `group_size` | `int` | 量化分组大小，用于分组量化时的参数 |
| `kv_quant_type` | `string` | KV Cache 量化类型，如 `KV8` 表示 8bit KV Cache |
| `kv_cache_type` | `string` | KV Cache 量化类型的别名，与 `kv_quant_type` 含义相同 |
| `fa_quant_type` | `string` | Flash Attention 量化类型，如 `FAQuant` |
| `reduce_quant_type` | `string` | 通信量化类型，如 `per_channel` |
| `metadata` | `object` | 其他元数据信息 |

#### 2. 量化类型枚举值

| 枚举值 | 说明 |
|--------|------|
| `W8A16` | W8A16量化，权重8bit，激活16bit |
| `W8A8` | W8A8量化，权重8bit，激活8bit |
| `W4A8` | W4A8量化，权重4bit，激活8bit |
| `W4A16` | W4A16量化，权重4bit，激活16bit |
| `W8A8_DYNAMIC` | W8A8动态量化，权重8bit，激活per-token动态量化 |
| `W4A8_DYNAMIC` | W4A8动态量化，权重4bit，激活per-token动态量化 |
| `W8A8S` | 稀疏量化，权重8bit，激活8bit，权重经过稀疏处理 |
| `W8A8SC` | 稀疏量化压缩后的权重 |
| `W16A16S` | W16A16s稀疏量化，权重16bit稀疏 |
| `W16A16SC` | W16A16s稀疏量化压缩后的权重 |
| `NF4` | Normal Float 4-Bit量化 |
| `FLOAT` | 浮点数（未量化） |
| `KV8` / `C8` | KV Cache 8bit量化 |
| `FAQuant` | Flash Attention 8bit量化 |

#### 3. 权重张量量化类型

除了上述全局元数据字段外，JSON 文件中的其他键值对表示模型中各个权重张量的量化类型。键为权重名称，值为该权重采用的量化类型。

例如：
```json
{
  "model.layers.0.self_attn.qkv_proj.weight": "W8A8"
}
```

表示 `model.layers.0.self_attn.qkv_proj.weight` 这个权重使用了 W8A8 量化方式。

## 权重类型详解

基于 `quant_model_description.json` 中的字段，本节详细介绍不同量化模式的参数结构。**不同量化模式的量化参数不同，safetensors权重文件和json描述文件也不同。**

### 各量化模式参数详解

#### 1. w8a16 量化模式

w8a16 是权重量化模式，只对权重进行 int8 量化，激活值保持浮点精度。

**量化参数**（在 safetensors 中的存储）：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | 量化后的权重数据 |
| `weight_scale` | float32 | 权重量化缩放因子 |
| `weight_offset` | float32 | 权重量化偏移因子（对称量化时为全0） |

**典型权重名称**：
```
model.layers.0.self_attn.qkv_proj.weight
model.layers.0.self_attn.qkv_proj.weight_scale
model.layers.0.self_attn.qkv_proj.weight_offset
```

**反量化公式**：
```python
deq_weight = (weight - weight_offset) * weight_scale
```

**quant_model_description.json 标识**：`W8A16`

---

#### 2. w8a8 量化模式

w8a8 是静态量化模式，对权重和激活值都进行 int8 量化。

**量化参数**（在 safetensors 中的存储）：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | 量化后的权重数据 |
| `input_scale` | float16/bfloat16 | 激活值量化缩放因子 |
| `input_offset` | float16/bfloat16 | 激活值量化偏移因子 |
| `deq_scale` | int64/float32 | 综合反量化缩放因子 (input_scale × weight_scale) |
| `quant_bias` | int32 | 反量化偏移系数 |

**典型权重名称**：
```
model.layers.0.self_attn.qkv_proj.weight
model.layers.0.self_attn.qkv_proj.input_scale
model.layers.0.self_attn.qkv_proj.input_offset
model.layers.0.self_attn.qkv_proj.deq_scale
model.layers.0.self_attn.qkv_proj.quant_bias
```

**量化/反量化公式**：
```python
# 量化
input_quant = input_fp / input_scale + input_offset
output_quant = input_quant * weight + quant_bias

# 反量化
output_dequant = output_quant * deq_scale
```

**quant_model_description.json 标识**：`W8A8`

---

#### 3. w4a8 量化模式

w4a8 是权重 int4 量化与激活值 int8 静态量化的混合模式。

**量化参数**（在 safetensors 中的存储）：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8/int4 | 量化后的权重数据（int4 打包存储） |
| `weight_scale` | float32 | 权重量化缩放因子 |

**典型权重名称**：
```
model.layers.0.self_attn.qkv_proj.weight
model.layers.0.self_attn.qkv_proj.weight_scale
```

**quant_model_description.json 标识**：`W4A8`

---

#### 4. w4a16 量化模式

w4a16 是权重量化 int4 模式，激活值保持浮点精度。

**量化参数**（在 safetensors 中的存储）：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8/int4 | 量化后的权重数据（int4 打包存储） |
| `weight_scale` | float32 | 权重量化缩放因子 |
| `weight_offset` | float32 | 权数量化偏移因子 |

**典型权重名称**：
```
model.layers.0.self_attn.qkv_proj.weight
model.layers.0.self_attn.qkv_proj.weight_scale
model.layers.0.self_attn.qkv_proj.weight_offset
```

**quant_model_description.json 标识**：`W4A16` 或 `NF4`

---

#### 5. w8a8c8 量化模式

w8a8c8 在 w8a8 基础上增加了 KV Cache 8bit 量化。

**量化参数**：包含 w8a8 的所有参数，加上 KV Cache 量化参数

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | 量化后的权重数据 |
| `input_scale` | float16/bfloat16 | 激活值量化缩放因子 |
| `input_offset` | float16/bfloat16 | 激活值量化偏移因子 |
| `deq_scale` | int64/float32 | 综合反量化缩放因子 |
| `quant_bias` | int32 | 反量化偏移系数 |
| `kv_cache_scale` | float32/float16 | KV Cache 量化缩放因子 |
| `kv_cache_offset` | float32/float16 | KV Cache 量化偏移因子 |

**quant_model_description.json 标识**：`W8A8`, `KV8` 或 `C8`

---

#### 6. w4a8c8 量化模式

w4a8c8 在 w4a8 基础上增加了 KV Cache 8bit 量化。

**量化参数**：包含 w4a8 的所有参数，加上 KV Cache 量化参数

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8/int4 | 量化后的权重数据 |
| `weight_scale` | float32 | 权重量化缩放因子 |
| `kv_cache_scale` | float32/float16 | KV Cache 量化缩放因子 |
| `kv_cache_offset` | float32/float16 | KV Cache 量化偏移因子 |

**quant_model_description.json 标识**：`W4A8`, `KV8` 或 `C8`

---

#### 7. w8a8s 量化模式（稀疏量化）

w8a8s 是稀疏量化模式，在 w8a8 基础上对权重进行稀疏处理。

**量化参数**（在 safetensors 中的存储）：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | 量化后的稀疏权重（非零值） |
| `weight_scale` | float32 | 权重量化缩放因子 |
| `weight_offset` | float32 | 权数量化偏移因子 |
| `input_scale` | float16/bfloat16 | 激活值量化缩放因子 |
| `input_offset` | float16/bfloat16 | 激活值量化偏移因子 |
| `deq_scale` | int64/float32 | 综合反量化缩放因子 |
| `quant_bias` | int32 | 反量化偏移系数 |

**quant_model_description.json 标识**：`W8A8S`

---

#### 8. w16a16s 量化模式（浮点稀疏量化）

w16a16s 是权重浮点稀疏量化模式。

**量化参数**（在 safetensors 中的存储）：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | float16/bfloat16 | 稀疏处理后的权重（非零值） |
| `weight_scale` | float16/bfloat16 | 缩放因子 |
| `scales_zp` | float16/bfloat16 | 打包的缩放因子和零点 |

**quant_model_description.json 标识**：`W16A16S`

---

#### 9. w4a4 量化模式（W4A4 动态量化）

w4a4 是极低比特量化模式，权重 int4 量化，激活值 per-token 动态量化。

**量化参数**（在 safetensors 中的存储）：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8/int4 | 量化后的权重数据（int4 打包存储） |
| `weight_scale` | float32 | 权重量化缩放因子 |

**重要说明**：激活值量化参数在推理时动态计算，不保存到权重文件中。

**quant_model_description.json 标识**：`W4A4_FLATQUANT_DYNAMIC`

### 量化模式参数对比汇总

| 量化模式 | weight | weight_scale | weight_offset | input_scale | input_offset | deq_scale | quant_bias | kv_cache_scale | kv_cache_offset |
|----------|--------|--------------|---------------|-------------|--------------|-----------|------------|----------------|-----------------|
| w8a16 | int8 | ✓ | ✓ | - | - | - | - | - | - |
| w8a8 | int8 | - | - | ✓ | ✓ | ✓ | ✓ | - | - |
| w4a8 | int4 | ✓ | - | - | - | - | - | - | - |
| w4a16 | int4 | ✓ | ✓ | - | - | - | - | - | - |
| w8a8c8 | int8 | - | - | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| w4a8c8 | int4 | ✓ | - | - | - | - | - | ✓ | ✓ |
| w8a8s | int8 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | - | - |
| w16a16s | fp16/bf16 | ✓ | - | - | - | - | - | - | - |
| w4a4 | int4 | ✓ | - | - | - | - | - | - | - |

> 注：✓ 表示该量化模式包含此参数，- 表示不包含
