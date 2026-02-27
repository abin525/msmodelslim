---
name: model-adapt-verify
description: >
  分步骤验证模型适配器是否能正确跑通msModelSlim量化流程。
  支持LLM和VLM（仅LLM部分），不支持多模态生成模型。
  
  验证流程分为4步：
  1. 安装匹配的transformers版本
  2. 生成测试模型（随机权重）
  3. 执行全回退量化
  4. 验证权重一致性
  
  支持的模型类型：LLM（Decoder-only语言模型）、VLM（视觉语言模型）
  不支持的模型类型：多模态生成模型、Encoder-only模型、非transformers架构模型
  
  触发条件：验证模型适配器、测试量化流程、adapter验证、分步验证
---

# 模型适配器验证 Skill

## 概述

本Skill用于验证模型适配器是否能正确跑通msModelSlim的量化流程。采用**分步骤执行**的方式，让Agent可以：
1. 逐步检查每个步骤的结果
2. 在失败时准确定位问题
3. 避免一步到位的黑盒验证

### 支持的模型类型

| 类型 | 支持 | 说明 |
|------|------|------|
| **LLM** | ✅ | Decoder-only语言模型（Llama、Qwen、Mistral、DeepSeek等） |
| **VLM** | ✅ | 视觉语言模型（**仅验证LLM部分**，如Qwen-VL、LLaVA等） |
| **多模态生成** | ❌ | 图像/视频/语音生成模型（Stable Diffusion、Flux、Wan等） |
| **Encoder-only** | ❌ | BERT等Encoder模型需要专门适配器 |
| **非transformers** | ❌ | 必须使用transformers库的模型 |

### 模型类型自动检测

验证脚本会自动检测模型类型：
- 如果检测到多模态生成模型，会直接拒绝并告知用户
- 如果检测到VLM，会只生成text_config部分的测试模型
- 如果检测到LLM，正常生成测试模型

## 验证流程（分4步）

### 步骤概览

```
┌─────────────────────────────────────────────────────────┐
│  Step 1: 环境准备                                        │
│  ├─ 读取model_path/config.json                           │
│  ├─ 提取transformers_version                             │
│  └─ pip install transformers==<version>                 │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│  Step 2: 生成测试模型                                    │
│  ├─ 检测模型类型（LLM/VLM/多模态生成）                   │
│  ├─ 复制配置文件（跳过safetensors）                      │
│  ├─ 缩小模型配置（2层、小hidden_size等）                 │
│  └─ 生成随机权重并保存                                   │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│  Step 3: 执行全回退量化                                  │
│  ├─ 生成全回退配置（exclude: ["*"]）                     │
│  ├─ 调用msmodelslim quant                                │
│  └─ 生成量化后的权重                                     │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│  Step 4: 验证权重一致性                                  │
│  ├─ 加载原始权重                                         │
│  ├─ 加载量化后的权重                                     │
│  └─ 比较权重差异                                         │
└─────────────────────────────────────────────────────────┘
```

### 为什么分步骤？

1. **问题定位更清晰**: 如果失败，知道是哪个步骤的问题
2. **中间结果可检查**: 每一步的输出都可以单独检查
3. **支持VLM特殊处理**: VLM需要只处理LLM部分，分步更灵活
4. **模型类型检查**: 在第一步就能拒绝不支持的模型类型
5. **环境版本可复现**: 先安装匹配的transformers版本，减少环境差异

## 使用方法

### 分步执行（推荐）

#### Step 1: 安装匹配的transformers版本

必须先根据模型的 `config.json` 安装对应版本：

```bash
TRANSFORMERS_VER=$(python - <<'PY'
import json
with open("/path/to/model/config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)
print(cfg.get("transformers_version", ""))
PY
)

if [ -n "$TRANSFORMERS_VER" ]; then
  pip install "transformers==$TRANSFORMERS_VER"
else
  echo "[WARN] config.json 中未找到 transformers_version，跳过安装"
fi
```

> 规则：如果你修改了任何 `modelslim` 代码，在继续后续步骤前必须执行一次 `bash install.sh` 重新安装工具。

#### Step 2: 生成测试模型

```bash
python scripts/step1_generate_test_model.py \
    --model-path /path/to/Qwen2.5-7B \
    --output-path /tmp/test_model \
    --num-layers 2 \
    --device cpu
```

输出：
```
============================================================
步骤1: 生成测试模型（随机权重）
============================================================
[INFO] 原始模型: /path/to/Qwen2.5-7B
[INFO] 测试模型: /tmp/test_model
[INFO] LLM层数: 2
[INFO] 设备: cpu

[STEP 1/4] 检查模型类型...
[OK] 模型类型: llm
[OK] 检测到Decoder-only LLM模型

[STEP 2/4] 复制配置文件...
[OK] 复制了 5 个文件

[STEP 3/4] 修改模型配置...
[INFO] 配置修改:
  num_hidden_layers: 2
  hidden_size: 3584 -> 768
  num_attention_heads: 28 -> 8
  intermediate_size: 18944 -> 2048

[STEP 4/4] 创建随机权重模型...
[INFO] 测试模型参数量: 312,456,789 (312.5M)

[OK] 测试模型生成成功!
[OK] 位置: /tmp/test_model
```

如果是不支持的模型类型：
```
[STEP 1/4] 检查模型类型...
[ERROR] 不支持自动适配: 检测到多模态生成模型（图像生成）。
        此类模型需要专门的多模态适配器，本工具仅支持LLM和VLM。
```

#### Step 3: 执行全回退量化

```bash
python scripts/step2_run_quantization.py \
    --model-path /tmp/test_model \
    --output-path /tmp/quantized_model \
    --model-type qwen2_5 \
    --device cpu
```

输出：
```
============================================================
步骤2: 执行全回退量化
============================================================
[INFO] 输入模型: /tmp/test_model
[INFO] 输出路径: /tmp/quantized_model
[INFO] 模型类型: qwen2_5
[INFO] 设备: cpu

[CMD] python -m msmodelslim quant --model_path /tmp/test_model ...

[OK] 检测到 1 个输出权重文件
[OK] 量化执行成功!
[OK] 输出位置: /tmp/quantized_model
```

#### Step 4: 验证权重一致性

```bash
python scripts/step3_verify_weights.py \
    --original-path /tmp/test_model \
    --quantized-path /tmp/quantized_model
```

输出（成功）：
```
============================================================
步骤3: 验证权重一致性
============================================================
[INFO] 原始模型: /tmp/test_model
[INFO] 量化模型: /tmp/quantized_model
[INFO] 容差: 1e-05

[STEP 1/2] 加载权重...
[OK] 原始权重: 147 个
[OK] 量化权重: 147 个

[STEP 2/2] 比较权重...
[INFO] 比较 147 个权重...

============================================================
验证结果
============================================================
[OK] 验证通过!
[OK] 所有权重一致
[INFO] 总权重数: 147
[INFO] 最大差异: 0.00e+00
[INFO] 平均差异: 0.00e+00
```

输出（失败）：
```
============================================================
验证结果
============================================================
[FAILED] 验证失败!
[INFO] 总权重数: 147
[INFO] 差异权重数: 3
[INFO] 最大差异: 1.23e-01

[DETAIL] 差异详情（前10个）:
  1. model.layers.0.self_attn.q_proj.weight: max_diff=1.23e-01
  2. model.layers.0.mlp.gate_proj.weight: max_diff=9.80e-02

[DIAGNOSIS] 可能原因:
  1. generate_model_visit 和 generate_model_forward 不一致
  2. 模型保存/加载逻辑有问题
  3. 适配器接口实现有误
```

### VLM模型验证

VLM模型只验证LLM部分：

```bash
# Step 1: 先安装匹配版本的transformers
# Step 2: 检测到会处理text_config
python scripts/step1_generate_test_model.py \
    --model-path /path/to/Qwen2.5-VL \
    --output-path /tmp/test_vlm

# 输出：
# [OK] 模型类型: vlm
# [OK] 检测到VLM模型，将仅生成LLM部分的测试模型
# [INFO] text_config修改:
#   num_hidden_layers: 2
#   hidden_size: ...

# Step 3 & 4: 正常执行
python scripts/step2_run_quantization.py ...
python scripts/step3_verify_weights.py ...
```

### 多模态生成模型的处理

如果检测到多模态生成模型，验证会立即失败并提示：

```bash
python scripts/step1_generate_test_model.py \
    --model-path /path/to/Stable-Diffusion \
    --output-path /tmp/test_sd

[ERROR] 不支持自动适配: 检测到多模态生成模型（图像生成）。
        此类模型需要专门的多模态适配器，本工具仅支持LLM和VLM。
```

**此时应该告诉用户**：
- 多模态生成模型需要专门的适配器设计
- 建议参考 `msmodelslim/model/flux1/`、`wan2_1/` 等现有实现
- 不能使用本验证工具

## 故障排查

### Step 1 失败：transformers安装失败

**症状**: `pip install "transformers==<version>"` 失败或版本冲突

**排查**:
1. 确认 `config.json` 中存在 `transformers_version`
2. 使用 `python -m pip install` 确保安装到当前解释器环境
3. 检查网络或镜像源配置

### Step 2 失败：模型类型不支持

**症状**: 检测到多模态生成模型或Encoder模型

**解决**: 
- 多模态生成模型需要手动设计适配器
- 参考现有实现（flux1、wan2_1、hunyuan_video）
- 不能使用本自动验证工具

### Step 3 失败：量化执行失败

**症状**: msmodelslim quant 报错

**排查**:
1. 检查模型类型是否在config.ini中注册
2. 检查适配器类是否正确实现
3. 使用 `--device cpu` 避免设备问题
4. 如果刚修改过 `modelslim`，先执行 `bash install.sh` 重新安装再重试

### Step 4 失败：权重不一致

**症状**: 最大差异 > 1e-5

**排查**:
1. 检查 `generate_model_visit` 和 `generate_model_forward` 是否一致
2. 检查是否遗漏了某些层
3. 检查输入数据传递是否正确

## 参考文件

- `scripts/step1_generate_test_model.py` - 步骤1：生成测试模型
- `scripts/step2_run_quantization.py` - 步骤2：执行量化
- `scripts/step3_verify_weights.py` - 步骤3：验证权重
