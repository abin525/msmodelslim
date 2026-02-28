---
name: model-adapt-verify
description: >
  用三步脚本验证模型适配器是否可跑通 msModelSlim 全回退量化流程。
  适用于 LLM 与 VLM（仅 text/LLM 部分），不适用于多模态生成模型。
  核心目标：快速定位失败阶段（建模 / 量化 / 权重一致性）。
---

# 模型适配器验证 Skill

## 作用与边界

这个 Skill 用于验证“适配器流程是否正确”，不是验证真实精度。

- 支持：Decoder-only LLM、VLM（仅 `text_config` / LLM 子模块）
- 不支持：多模态生成模型（图像/视频/语音生成）、非 transformers 架构
- 验证标准：全回退配置下，量化前后权重应一致（或在容差内）

## 使用方法

### 1) 环境准备（强烈建议）

先按模型 `config.json` 对齐 `transformers` 版本，减少环境噪声：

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

如果你刚改过 `modelslim` 代码，请先重新安装：
```bash
bash install.sh
```

### 2) 使用 ModelScope 下载模型（仅下载非权重文件）

当你只需要模型结构与配置文件（用于生成随机测试权重），不需要下载大体积原始权重时，可用 `--exclude` 排除 `safetensors`：

modelscope download --help

    usage: modelscope <command> [<args>] download [-h] --model MODEL [--revision REVISION] [--cache_dir CACHE_DIR] [--local_dir LOCAL_DIR] [--include [INCLUDE ...]] [--exclude [EXCLUDE ...]] [files ...]
    
    positional arguments:
      files                 Specify relative path to the repository file(s) to download.(e.g 'tokenizer.json', 'onnx/decoder_model.onnx').
    
    options:
      -h, --help            show this help message and exit
      --model MODEL         The model id to be downloaded.
      --revision REVISION   Revision of the model.
      --cache_dir CACHE_DIR
                            Cache directory to save model.
      --local_dir LOCAL_DIR
                            File will be downloaded to local location specified bylocal_dir, in this case, cache_dir parameter will be ignored.
      --include [INCLUDE ...]
                            Glob patterns to match files to download.Ignored if file is specified
      --exclude [EXCLUDE ...]
                            Glob patterns to exclude from files to download.Ignored if file is specified

常用说明：
- `--exclude '*.safetensors'`：跳过 safetensors 权重文件，仅保留配置/分词器等非权重文件
- `--local_dir`：建议指定到独立目录，便于后续 `--model-path` 直接复用
- 下载命令细节可参考 ModelScope 文档

### 3) 生成随机权重测试模型

```bash
python scripts/step1_generate_test_model.py \
    --model-path /path/to/Qwen2.5-7B \
    --output-path /tmp/test_model \
    --num-layers 2 \
    --device cpu
```

成功标志：输出中出现 `测试模型生成成功`。  
如果模型不支持，会在这一步直接报错并退出。

### 4) 执行全回退量化

```bash
python scripts/step2_run_quantization.py \
    --model-path /tmp/test_model \
    --output-path /tmp/quantized_model \
    --model-type qwen2_5 \
    --device cpu
```

成功标志：输出中出现 `量化执行成功`，且输出目录有权重文件。

### 5) 验证权重一致性

```bash
python scripts/step3_verify_weights.py \
    --original-path /tmp/test_model \
    --quantized-path /tmp/quantized_model \
    --packed-path /path/to/packed_model  # 可选：用于检查 packed->unpacked 一致性
```

成功标志：输出中出现 `验证通过`。  
失败时会打印差异层与可能原因（重点关注 `generate_model_visit` / `generate_model_forward` 一致性）。

### 6) 执行全模型 W8A8 静态量化并检查描述文件

使用静态量化配置（示例见 `references/w8a8_static_full_model.yaml`）：

```bash
msmodelslim quant \
  --model_type <your_model_type> \
  --model_path /tmp/test_model \
  --save_path /tmp/quantized_w8a8_static \
  --device cpu \
  --config_path references/w8a8_static_full_model.yaml \
  --trust_remote_code True
```

使用 `scripts/step4_verify_quant_description.py` 验证量化结果：

```bash
python scripts/step4_verify_quant_description.py \
  --desc-path /tmp/quantized_w8a8_static \
  --rules-path references/verify_rules_w8a8_static.json
```

### 7) 执行全模型 W8A8 动态量化并检查描述文件

使用动态量化配置（示例见 `references/w8a8_dynamic_full_model.yaml`）：

```bash
msmodelslim quant \
  --model_type <your_model_type> \
  --model_path /tmp/test_model \
  --save_path /tmp/quantized_w8a8_dynamic \
  --device cpu \
  --config_path references/w8a8_dynamic_full_model.yaml \
  --trust_remote_code True
```

使用 `scripts/step4_verify_quant_description.py` 验证量化结果：

```bash
python scripts/step4_verify_quant_description.py \
  --desc-path /tmp/quantized_w8a8_dynamic \
  --rules-path references/verify_rules_w8a8_dynamic.json
```

## 快速判定规则

- 第 3 步失败（脚本 step1）：优先看模型类型是否在本 Skill 适用范围
- 第 4 步失败（脚本 step2）：优先看 `--model-type` 是否正确、适配器是否已注册、环境是否重装
- 第 5 步失败（脚本 step3）：优先看权重键/形状是否一致、核心接口实现是否对齐
- 第 5 步（带 `--packed-path`）失败：优先看 MoE packed 权重是否正确 unpack 到线性 experts
- 第 6/7 步失败：优先检查对应 YAML 配置是否为全模型量化、并确认输出目录存在 `quant_weight_description.json`

## VLM 与不支持模型说明

- VLM：脚本会自动仅处理 `text_config`，可按相同步骤验证
- 多模态生成模型：脚本会拒绝；需单独设计生成类模型适配器，不适用本 Skill

## 故障排查

### 环境问题：`transformers` 安装或版本冲突

**症状**：安装失败、导入异常、行为与模型不匹配  
**处理**：
1. 用 `python -m pip install` 安装到当前解释器
2. 优先使用模型 `config.json` 中声明的版本
3. 检查网络/镜像源

### 第 3 步失败（脚本 step1）：测试模型生成失败

**症状**：模型类型不支持、`config.json` 缺失、随机权重初始化失败  
**处理**：
1. 检查模型目录结构是否完整
2. 使用 `--device cpu` 排除设备问题
3. VLM 只验证 LLM 部分，属于预期行为

### 第 4 步失败（脚本 step2）：量化命令报错

**症状**：`msmodelslim quant` 返回非零  
**处理**：
1. 检查 `--model-type` 与适配器注册
2. 检查配置文件是否为全回退（`exclude: ["*"]`）
3. 若改过 `modelslim`，先 `bash install.sh` 后重试

### 第 5 步失败（脚本 step3）：权重不一致

**症状**：`max_diff > tolerance` 或存在缺失键  
**处理**：
1. 对齐 `generate_model_visit` 与 `generate_model_forward` 逻辑
2. 检查权重保存/加载路径与命名
3. 检查是否遗漏层或形状变更

### 第 5 步扩展检查（脚本 step3）：packed->unpacked 前后权重一致性

当模型包含 MoE 融合结构时，建议在第 5 步提供 `--packed-path`，让脚本额外执行：
- `packed -> unpacked` 与 `original` 的共同键一致性检查
- `packed -> unpacked` 与 `quantized` 的共同键一致性检查

这可以快速发现“适配器拆分逻辑错误”问题（如维度拆分错误、转置遗漏、键名映射错误）。

### 第 5 步特例（脚本 step3）：全回退后缺失部分权重

**症状**：第 5 步报缺失键，但主要是某些固定张量（常见于归一化统计量、旋转位置编码缓存等）  
**可能原因**：这些张量在模型中是 `buffer`，而不是 `parameter`，导致在当前流程下未被纳入需比对/保存的权重集合  
**处理**：
1. 在模型适配器中定位缺失键对应张量的定义位置
2. 将需要参与保存与比对的关键 `buffer` 改为 `parameter`（或确保其被显式持久化）
3. 若是 MoE 融合权重，先确认是否正确做了 unpack（必要时使用 `--packed-path` 辅助定位）
4. 重新执行三步验证，确认缺失键消失且一致性通过

### 第 6/7 步失败：量化描述文件不符合预期

**症状**：`quant_weight_description.json` 不存在，或线性层标签与预期类型不匹配  
**处理**：
1. 检查量化命令 `--config_path` 是否指向正确 YAML
2. 检查 YAML 是否全模型量化（`include: ["*"]`，无误回退）
3. 检查静态配置标签应为 `W8A8`，动态配置标签应为 `W8A8_DYNAMIC`
4. 重点检查线性层（`q/k/v/o_proj`、`gate/up/down_proj`）是否都打上预期标签
5. 检查输出目录是否为本次量化最新结果（避免读到旧目录）
6. 检查 `references/verify_rules_*.json` 中的关键字是否覆盖了模型实际的线性层命名

## 参考文件

- `scripts/step1_generate_test_model.py`：生成随机权重测试模型，并做模型类型检查
- `scripts/step2_run_quantization.py`：创建/使用全回退配置并执行量化
- `scripts/step3_verify_weights.py`：比较量化前后权重一致性
- `scripts/step4_verify_quant_description.py`：验证量化描述文件是否符合预期
- `references/fallback_config.yaml`：全回退配置样例
- `references/w8a8_static_full_model.yaml`：全模型 W8A8 静态量化配置示例
- `references/w8a8_dynamic_full_model.yaml`：全模型 W8A8 动态量化配置示例
- `references/verify_rules_w8a8_static.json`：静态量化校验规则示例
- `references/verify_rules_w8a8_dynamic.json`：动态量化校验规则示例
- `scripts/verify_adapter.py`：一键式验证入口（调试时建议优先使用三步脚本）
