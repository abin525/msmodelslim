# AscendV1 格式说明

## 简介

AscendV1 是 msModelSlim 面向昇腾 NPU 推理的量化权重格式，由 `AscendV1Saver` 导出。推理框架（MindIE、vLLM Ascend等）通过 `quant_model_description.json` 识别各张量的量化类型，并从 `quant_model_weights.safetensors` 加载对应参数。

> 关于一键量化输出目录结构、QuaRot 与 debug 信息，请参阅 [一键量化生成结果](../feature_guide/quick_quantization_v1/quantization_result.md)。

## YAML 配置

```yaml
spec:
  save:
    - type: "ascendv1_saver"
      part_file_size: 4
```

### 配置参数

| 参数 | **类型** | 默认值 | 说明 |
|------|------|--------|------|
| `type` | string | `"ascendv1_saver"` | 保存器类型标识，固定值 |
| `part_file_size` | int | `4` | 权重分片大小（GB）；`0` 表示不分片 |
| `ext` | object | `{}` | 扩展配置 |

## 导出产物

```
save_directory/
├── quant_model_description.json         # 量化权重描述文件
├── quant_model_weights.safetensors      # 量化权重（可分片）
├── quant_model_weights.safetensors.index.json  # 分片索引（可选）
├── config.json                          # 复制的 HF 配置（移除 quantization_config）
└── （其他 HF 辅助文件）
```

`quant_model_description.json` 中，每个张量键对应一个量化类型标识；同一 Linear 层的所有参数（weight、scale 等）共享相同的类型标识。

## quant_model_description.json

### 全局元数据字段

| 字段名 | 类型 | 说明 |
|--------|------|------|
| `model_quant_type` | string | 模型整体量化类型（混合量化时取优先级最高者） |
| `version` | string | 格式版本，当前 `"1.0.0"` |
| `group_size` | int | 分组量化时的 group 大小 |
| `kv_quant_type` / `kv_cache_type` | string | KV Cache 量化类型 |
| `fa_quant_type` | string | Flash Attention 量化类型 |
| `reduce_quant_type` | string | 通信量化类型 |
| `metadata` | object | 扩展元数据（如 QuaRot 信息） |
| `optional` | object | 可选导出件（如 QuaRot 全局旋转矩阵路径） |

### 量化类型优先级

当模型中存在多种量化类型时，`model_quant_type` 按以下优先级（列表越靠后优先级越高）选取：

```
FLOAT → W16A16S → W8A16 → W8A8_DYNAMIC → W8A8_MIX → W8A8
→ WFP8AFP8_DYNAMIC → W8A8_MXFP8 → W4A8_MXFP
→ W4A4_DYNAMIC → W4A4_MXFP4 → W4A4_MXFP4_DUALSCALE
```

### 量化类型枚举

| 枚举值 | 说明 |
|--------|------|
| `FLOAT` | 浮点数（未量化） |
| `W16A16S` | W16A16 稀疏量化 |
| `W8A8` | W8A8 静态量化 |
| `W8A8_DYNAMIC` | W8A8 动态量化（激活 per-token） |
| `W8A8_MIX` | W8A8 混合量化（PDMIX） |
| `W8A16` | 权 8bit、激活 16bit |
| `W4A4_DYNAMIC` | W4A4 动态量化 |
| `W4A8_DYNAMIC` | W4A8 动态量化 |
| `WFP8AFP8_DYNAMIC` | FP8 动态量化 |
| `W8A8_MXFP8` | MXFP8 量化 |
| `W4A8_MXFP` | W4A8 MXFP 量化 |
| `W4A4_MXFP4` | W4A4 MXFP4 量化 |
| `W4A4_MXFP4_DUALSCALE` | W4A4 MXFP4 双 scale 量化 |
| `C8` | KV Cache 8bit 量化 |
| `FAQuant` | Flash Attention 量化 |

其余键值对为 `{张量名}: {量化类型}`，例如 `"model.layers.0.self_attn.q_proj.weight": "W8A8"`。

---

## 各量化模式详解

### FLOAT（未量化）

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | float16/bfloat16 | 原始浮点权重 |
| `bias` | float16/bfloat16 | 偏置（可选） |

---

### W16A16S（稀疏量化）

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | float16/bfloat16 | 稀疏处理后的权重 |
| `scale` | float16/bfloat16 | 缩放因子 |

---

### W8A8（静态量化）

W8A8 对权重和激活均进行 int8 静态量化，是昇腾推理最常用的格式之一。

#### 量化参数

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | 量化后的权重 |
| `quant_bias` | int32 | 量化偏置 |
| `input_scale` | float32 | 激活量化 scale |
| `input_offset` | float32 | 激活量化 zero-point |
| `deq_scale` | int64/float32 | 综合反量化 scale |
| `bias` | float32 | 原始浮点偏置（可选，标识为 FLOAT） |

#### 量化与反量化公式

**权重量化**（per-channel 对称）：

```python
quant_weight = round(weight / weight_scale)
```

**激活量化**（per-tensor 非对称）：

```python
quant_act = round(act / input_scale + input_offset)
```

**导出时派生参数**（`AscendV1Saver.on_w8a8_static`）：

```python
deq_scale = input_scale * weight_scale
correction = sum(quant_weight, dim=1) * input_offset
quant_bias = round(bias / deq_scale - correction)
```

**推理反量化**（概念公式）：

```python
deq_weight = quant_weight * deq_scale
output = quant_act * input_scale - input_offset * deq_scale + quant_bias + bias
```

#### deq_scale 存储规则

- 模型全局 dtype 为 **bfloat16** 时：`deq_scale` 以 **float32** 存储
- 否则：将 float32 的位模式 reinterpret 为 **int64** 存储（推理侧加载后 cast 回 float32 以加速）

---

### W8A8_DYNAMIC（动态量化）

权重 int8 per-channel 静态量化，激活 per-token 动态量化。

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | 量化权重 |
| `weight_scale` | float32 | 权重量化 scale |
| `weight_offset` | float32 | 权重量化 zero-point（对称量化时为 0） |
| `bias` | float32 | 原始浮点偏置（可选） |

**反量化公式**：

```python
deq_weight = (weight - weight_offset) * weight_scale
```

激活量化参数在推理时动态计算，不写入权重文件。

---

### W8A8_MIX（混合量化 / PDMIX）

结合 W8A8 静态激活量化与 W8A8 动态权重量化的混合模式，参数为 W8A8 与 W8A8_DYNAMIC 的并集：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | 量化权重 |
| `quant_bias` | int32 | 量化偏置 |
| `input_scale` | float32 | 激活量化 scale |
| `input_offset` | float32 | 激活量化 zero-point |
| `deq_scale` | int64/float32 | 综合反量化 scale |
| `weight_scale` | float32 | 权重量化 scale |
| `weight_offset` | float32 | 权重量化 zero-point |
| `bias` | float32 | 原始浮点偏置（可选） |

`deq_scale` 与 `quant_bias` 的推导公式与 W8A8 静态相同。

---

### W8A16（权重量化）

仅权重量化，激活保持浮点精度。

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | 量化权重 |
| `weight_scale` | float32 | 权重量化 scale |
| `weight_offset` | float32 | 权重量化 zero-point |
| `bias` | float32 | 原始浮点偏置（可选） |

**反量化公式**：

```python
deq_weight = (weight - weight_offset) * weight_scale
```

---

### W4A4_DYNAMIC（W4A4 动态量化）

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | int4 打包存储 |
| `weight_scale` | float32 | 权重量化 scale |
| `weight_offset` | float32 | 权重量化 zero-point |
| `bias` | float32 | 原始浮点偏置（可选） |

激活量化参数推理时动态计算，不保存。

---

### W4A8_DYNAMIC（W4A8 动态量化）

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8 | int4 打包存储 |
| `weight_scale` | float32 | 权重量化 scale |
| `weight_offset` | float32 | 权重量化 zero-point |
| `scale_bias` | float32 | 反量化额外调整因子 |
| `bias` | float32 | 原始浮点偏置（可选） |

**反量化公式**：

```python
deq_weight = (weight - weight_offset) * weight_scale + scale_bias
```

---

### WFP8AFP8_DYNAMIC（FP8 动态量化）

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | float8_e4m3fn | FP8 权重 |
| `weight_scale` | float32 | 权重量化 scale |
| `weight_offset` | float32 | 权重量化 zero-point |
| `bias` | float32 | 原始浮点偏置（可选） |

---

### MXFP 系列（W8A8_MXFP8 / W4A8_MXFP / W4A4_MXFP4）

MX（Microscaling）格式使用 FP8/FP4 权重与 block-wise scale。

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | float8_e4m3fn / uint8(packed fp4) | 量化权重 |
| `weight_scale` | uint8 | scale（**+127 偏移**后存储，范围 0~255） |
| `bias` | float32 | 原始浮点偏置（可选） |

**scale 偏移**：导出时 `weight_scale_stored = weight_scale + 127`，将 -127~128 映射到 uint8 范围。

#### W4A4_MXFP4_DUALSCALE

在 W4A4_MXFP4 基础上额外包含：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight_dual_scale` | float32 | 第二路 scale |

---

### C8（KV Cache 量化）

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `kv_cache_scale` | float32/float16 | KV Cache 量化 scale |
| `kv_cache_offset` | float32/float16 | KV Cache 量化 zero-point |

---

### FAQuant（Flash Attention 量化）

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `scale` | float16/bfloat16 | 量化 scale |
| `offset` | float16/bfloat16 | 量化 zero-point |

---

### FlatQuant（动态/静态）

FlatQuant 结合线性变换的量化方法，额外包含变换矩阵：

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `weight` | int8/int32 | 量化权重 |
| `weight_scale` / `weight_offset` | float32 | 权重量化参数 |
| `input_scale` / `input_offset` | float32 | 激活量化参数 |
| `deq_scale` | float32 | 综合反量化 scale |
| `quant_bias` | int32 | 量化偏置 |
| `left_trans` / `right_trans` | float32 | 特征变换矩阵 |
| `clip_ratio` | float32 | 裁剪比例 |
| `bias` | float32 | 原始浮点偏置（可选） |

标识：`W8A8_FLATQUANT_DYNAMIC` 或 `W4A8_FLATQUANT_DYNAMIC`。

---

### NonFusionSmoothQuant（平滑量化）

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| `div.mul_scale` | float32 | 平滑缩放因子 |
| 内层 Linear 参数 | - | 由内层量化类型决定 |

内层权重在 description 中标识为 `FLOAT`。

---

## 参数对照总表

| 参数 | FLOAT | W16A16S | W8A8 | W8A8_DYN | W8A8_MIX | W8A16 | W4A4_DYN | W4A8_DYN | WFP8 | MXFP | C8 | FAQuant |
|------|:-----:|:-------:|:----:|:--------:|:--------:|:-----:|:--------:|:--------:|:----:|:----:|:--:|:-------:|
| weight | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | - | - |
| bias | ✓ | - | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | - | - |
| quant_bias | - | - | ✓ | - | ✓ | - | - | - | - | - | - | - |
| input_scale | - | - | ✓ | - | ✓ | - | - | - | - | - | - | - |
| input_offset | - | - | ✓ | - | ✓ | - | - | - | - | - | - | - |
| deq_scale | - | - | ✓ | - | ✓ | - | - | - | - | - | - | - |
| weight_scale | - | - | - | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓(+127) | - | - |
| weight_offset | - | - | - | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | - | - | - |
| scale_bias | - | - | - | - | - | - | - | ✓ | - | - | - | - |
| scale (sparse) | - | ✓ | - | - | - | - | - | - | - | - | - | - |
| kv_cache_scale/offset | - | - | - | - | - | - | - | - | - | - | ✓ | - |
| scale/offset (FA) | - | - | - | - | - | - | - | - | - | - | - | ✓ |

> W8A8_DYN = W8A8_DYNAMIC；W4A4_DYN = W4A4_DYNAMIC；W4A8_DYN = W4A8_DYNAMIC；WFP8 = WFP8AFP8_DYNAMIC；MXFP = W8A8_MXFP8 / W4A8_MXFP / W4A4_MXFP4 系列。

---


详见 [compressed-tensors 格式说明](compressed_tensors.md)。

## 相关文档

- [格式支持矩阵](README.md)
- [一键量化生成结果](../feature_guide/quick_quantization_v1/quantization_result.md)
- [权重在加速库/MindIE 中的使用](../case_studies/quantization_weight_use_cases_in_acceleration_and_mindie_torch.md)
