# 一键量化生成结果

## 简介

本文档详细介绍一键量化功能生成的输出文件结构，帮助用户理解量化结果的组织方式以及各个文件的作用。

## 生成文件概述

执行一键量化命令后，会在指定的 `save_path` 目录下生成以下文件：

```bash
├── config.json                          # 原始模型配置文件
├── generation_config.json               # 原始生成配置文件
├── quant_model_description.json         # 量化权重描述文件
├── quant_model_weight_w8a8.safetensors  # 量化权重文件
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
| `quant_model_weight_w8a8.safetensors` | **量化权重文件**，包含实际存储的量化后的模型权重数据 |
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
| `W4A16` | W4A16量化，权重4bit，激活16bit |
| `W8A8` | W8A8量化，权重8bit，激活8bit，对称量化 |
| `W8A8S` | 稀疏量化，权重8bit，激活8bit，权重经过稀疏处理 |
| `W8A8SC` | 稀疏量化压缩后的权重 |
| `W8A8_DYNAMIC` | W8A8静态量化与per-token动态量化混合量化 |
| `W4A8_DYNAMIC` | W4A8静态量化与per-token动态量化混合量化 |
| `W8A8_MIX` | W8A8 Per-tensor/Per-token 参数混合导出 |
| `W8A8_TIMESTEP` | 分时间步量化，常用于扩散模型 |
| `NF4` | Normal Float 4-Bit量化 |
| `W16A16S` | W16A16s稀疏量化 |
| `W16A16SC` | W16A16s稀疏量化压缩后的权重 |
| `FLOAT` | 浮点数（未量化） |
| `KV8` | KV Cache 8bit量化 |
| `FAQuant` | Flash Attention 8bit量化 |
| `UNKNOWN` | 未知类型 |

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

基于 `quant_model_description.json` 中的字段，本节详细介绍量化权重的类型及其含义。

### 量化类型组成

量化类型通常由 **权重量化（Weight）** 和 **激活量化（Activation）** 两部分组成，格式为 `W{weight_bit}A{activation_bit}`。

### 权重类型详解

#### 1. `weight` - 量化权重

`weight` 是指模型中线性层（如 `qkv_proj`、`o_proj`、`mlp.gate_proj` 等）的权重参数经过量化后的数据。

**存储位置**：`quant_model_weight_w8a8.safetensors` 文件中

**量化特点**：
- 权重量化通常在离线阶段完成，推理时直接使用量化后的权重
- 支持多种量化粒度：
  - **per_channel（逐通道）**：每个输出通道独立量化，精度较高
  - **per_tensor（逐张量）**：整个权重张量共用量化参数，压缩率高

#### 2. `weight_scale` - 权重量化缩放因子

`weight_scale` 是权重量化过程中用于将量化值还原为浮点值的缩放因子。

**计算公式**：
```
float_value = int_value * scale
```

**存储方式**：
- 对于 **per_channel** 量化：scale 的形状为 `[out_channels, 1]`
- 对于 **per_tensor** 量化：scale 为标量

**在 safetensors 中的典型名称**：
```
model.layers.0.self_attn.qkv_proj.weight_scale
```

### 激活值类型详解

#### 1. `activation` - 激活值

激活值是模型在前向推理过程中，权重与输入数据进行矩阵乘法运算后产生的中间结果。

**重要说明**：**激活值本身不会被保存到量化权重文件中**。激活值是推理过程中的运行时数据，不需要持久化存储。

**量化特点**：
- 激活值量化分为 **静态量化** 和 **动态量化** 两种模式
- **静态量化（per_tensor）**：在校准阶段统计并固定量化参数，推理时直接使用
- **动态量化（per_token）**：在推理时为每个 token 动态计算量化参数

#### 2. `activation_scale` - 激活值缩放因子

虽然激活值本身不会被保存，但**激活值的缩放因子会被保存**，用于推理时对激活值进行反量化。

根据不同的量化配置，会保存以下缩放因子：

| 缩放因子类型 | 字段名 | 说明 |
|-------------|--------|------|
| `input_scale` | `{layer_name}.input_scale` | 激活值量化缩放因子 |
| `deq_scale` | `{layer_name}.deq_scale` | 综合缩放因子 (input_scale × weight_scale)，常用于 W8A8 量化 |
| `smooth_scale` | `{layer_name}.smooth_scale` | 平滑算法缩放因子，用于离群值抑制 |

### 其他权重类型

根据不同的量化配置，还可能包含以下类型的权重：

| 权重类型 | 说明 |
|----------|------|
| `kv_cache` | KV Cache 量化权重，用于缓存 Key 和 Value |
| `smooth_scale` | 平滑算法的缩放因子，用于离群值抑制 |
| `input_scale` | 输入缩放因子 |
| `output_scale` | 输出缩放因子 |

