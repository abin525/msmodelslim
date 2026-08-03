# 量化 Debug 分析与可视化指南

## 1. 概述

`--debug` 模式可在权重量化过程中自动记录每层量化前后的数据分布，包括**权重分布**和**激活值分布**。量化结束后可通过分析脚本生成可视化报告，帮助判断各层量化精度损失情况。

---

## 2. 使用条件

### 2.1 硬件 / 软件要求

- 任意支持 `msmodelslim quant` 的硬件（NPU / CPU）
- `msmodelslim` 已通过 `pip install -e .` 安装（需安装 safetensors 以保存完整 tensor 数据）

### 2.2 校准集要求

- **激活值记录需要校准集**。debug 模式下 `is_data_free()` 强制返回 `False`，管线会加载校准数据运行 forward pass。
- 如果 YAML 中未配置 `dataset` 字段或数据集不存在，量化会因缺少校准数据而失败。
- 权重记录不需要校准集（通过 `weight_quantizer.forward(None)` 直接计算）。

### 2.3 离群值抑制（iter_smooth）

- **不需要 `iter_smooth` 也能正常工作**，debug 功能独立于离群值抑制。
- 若 YAML 中配置了 `iter_smooth`，记录的权重 / 激活值为**平滑之后**的分布；若要记录平滑前的原始分布，需额外在 `IterSmoothProcessor` 之前插入记录逻辑。
- 示例 YAML：

```yaml
spec:
  process:
    - type: "iter_smooth"       # 可选
      include: ["*"]
    - type: "linear_quant"      # 必须
      qconfig: ...
      include: ["*self_attn*", "*mlp*"]
  dataset: "mix_calib.jsonl"    # 必需（激活值记录需要）
```

### 2.4 数据去重

当管线中存在多个 calibration step（如 `iter_smooth` + `linear_quant` 各跑一次 forward）时，同一层会产生多条记录。分析脚本自动按 `name` 字段聚合，对分布统计取平均值。

---

## 3. 使用方法

### 3.1 带 debug 的量化

```bash
# 仅记录分布统计（轻量）
msmodelslim quant \
  --model_type Qwen3-32B \
  --model_path /home/data/Qwen3-32B \
  --save_path /home/zhangjinghao/qwen3_32b_w8a8_debug \
  --config_path /home/zhangjinghao/lab_practice/qwen3/qwen3-32b-w8a8.yaml \
  --trust_remote_code True \
  --debug

# 额外保存第 3、6、9 层的完整 tensor（便于逐元素误差分析）
msmodelslim quant ... --debug --debug_layers 3 6 9
```

### 3.2 可视化分析

```bash
# 终端输出 + 生成图表
python scripts/analyze_debug.py /path/to/debug_info.json

# 仅终端输出，不生成图表
python scripts/analyze_debug.py /path/to/debug_info.json --no-plot
```

---

## 4. 输出产物

量化结束后在 `{{ save_path }}/debug_info/` 下生成：

| 文件 | 内容 | 大小 |
|------|------|------|
| `debug_info.json` | 所有层的分布统计（min/max/mean/std/直方图） | 几十 MB |
| `debug_info.safetensors` | `--debug_layers` 指定层的完整 tensor | 视层数而定 |

### 4.1 终端输出示例

```
  Weight 绝对值最大的前 10 层:
  Rank  Layer    Float [min, max]   |max|(float)   Quant [min, max]   |max|(quant)
     1  layers.58.mlp.down_proj  [-173.0, 16.8]  173.0  [-174.0, 16.3]  174.0
     2  ...
  总计 494 层
  平均 |max|(float)=3.60  |max|(quant)=3.61

  Activation 绝对值最大的前 10 层:
  ...
```

### 4.2 图表说明

| 文件名 | 内容 |
|--------|------|
| `range_weight.png` | 每层权重 float/quant 的 [min, max] 填充范围 |
| `range_activation.png` | 每层激活值 float/quant 的 [min, max] 填充范围 |

蓝色为 float（量化前），橙色为 quant（量化后），重叠程度反映量化对值域的影响。

---

## 5. 信息流架构

### 5.1 修改的文件清单

| 文件 | 修改内容 |
|------|----------|
| `cli/__main__.py` | 新增 `--debug` 和 `--debug_layers` CLI 参数 |
| `cli/naive_quantization/__main__.py` | 传递 `debug_layers` 到 `QuantServiceProxy` |
| `core/quant_service/proxy/quant_service.py` | `QuantServiceProxy` 接收并传递 `debug_layers` |
| `core/quant_service/interface.py` | `IQuantService.quantize()` 添加 `**kwargs` |
| `core/quant_service/modelslim_v1/quant_service.py` | 在 context 中存储 `debug_layers` |
| `core/quant_service/multimodal_vlm_v1/quant_service.py` | 同上（VLM 后端支持） |
| `core/quant_service/modelslim_v0/quant_service.py` | 添加 `**kwargs` 兼容 |
| `core/quant_service/multimodal_sd_v1/quant_service.py` | 同上 |
| `core/quantizer/linear.py` | `LinearQuantizer.setup()`/`forward()` 中添加 debug 记录逻辑 |
| **`processor/quant/linear.py`** | **核心改动**：权重记录 + 激活值 debug 启用 + `is_data_free()` 覆写 |
| **`processor/debug/`** 🆕 | 新模块：`activation_debug.py` + `__init__.py` |
| `scripts/analyze_debug.py` | 分析脚本：聚合去重 + 终端 Top 10 + 图表 |

### 5.2 数据流

```
msmodelslim quant --debug --debug_layers 3 6 9
  │
  ├─ CLI 解析参数
  │
  ├─ QuantServiceProxy(debug_layers=[3,6,9])
  │
  ├─ quant_service.quantize()
  │   └─ ctx["quant_debug"].state["debug_layers"] = [3,6,9]
  │
  ├─ runner.run()  → 逐 block 执行
  │   │
  │   ├─ [可选] IterSmoothProcessor.preprocess/process/postprocess
  │   │
  │   ├─ LinearQuantProcessor.preprocess()
  │   │   ├─ _install_quantizer()
  │   │   │   └─ _process_linear()
  │   │   │       ├─ _record_weight_distribution()         ← 权重记录
  │   │   │       │   ├─ float_weight = module.weight
  │   │   │       │   ├─ quant_weight = weight_quantizer.forward(None)
  │   │   │       │   └─ ctx[...].debug["layer_weights"].append({...})
  │   │   │       │
  │   │   │       └─ quantizer._debug_enabled = True        ← 启用激活记录
  │   │   │
  │   │   └─ is_data_free() → False (debug 时强制返回 False)
  │   │
  │   ├─ LinearQuantProcessor.process()
  │   │   └─ forward pass → LinearQuantizer.forward()
  │   │       ├─ float_x_capture = x.detach()               ← 量化前激活值
  │   │       ├─ x = input_quantizer(x)                     ← 量化
  │   │       ├─ quant_x_capture = x.detach()               ← 量化后激活值
  │   │       └─ record_activation_in_context()             ← 激活值记录
  │   │           └─ ctx[...].debug["layer_activations"].append({...})
  │   │
  │   └─ LinearQuantProcessor.postprocess()
  │       └─ _deploy()
  │
  └─ DebugInfoPersistence.save_from_context(ctx)
      ├─ debug_info.json       → 分布统计
      └─ debug_info.safetensors → 完整 tensor（--debug_layers 指定层）
```

### 5.3 权重记录（`layer_weights`）

在 `_process_linear()` 中完成，**不需要 forward pass**。

| 步骤 | 代码 | 说明 |
|------|------|------|
| 1. 获取原始权重 | `module.weight.detach()` | Float32 原始权重 |
| 2. 获取量化后权重 | `weight_quantizer.forward(None)` | 触发 data-free 量化，返回反量化后的伪量化权重 |
| 3. 计算分布统计 | `compute_activation_distribution()` | min、max、mean、std + 10-bin 直方图 |
| 4. 存储到 context | `ctx["quant_debug"].debug["layer_weights"]` | 写入内存中的 DebugDict |

### 5.4 激活值记录（`layer_activations`）

在 `LinearQuantizer.forward()` 中完成，**需要 forward pass**。

| 步骤 | 代码 | 说明 |
|------|------|------|
| 1. 触发条件 | `_debug_enabled == True` | 由 `_process_linear()` 设置 |
| 2. 捕获 float 输入 | `float_x_capture = x.detach()` | 量化器接收的原始输入 |
| 3. 执行量化 | `x = self.input_quantizer(x)` | 量化 + 反量化 |
| 4. 捕获 quant 输入 | `quant_x_capture = x.detach()` | 量化后恢复的浮点值 |
| 5. 调用记录函数 | `record_activation_in_context()` | 计算统计 + 写入 context |

### 5.5 关键机制：`is_data_free()` 覆写

```python
def is_data_free(self) -> bool:
    ctx = get_current_context()
    if ctx is not None and ctx.is_enable_debug():
        return False       # debug 时强制返回 False
    return LinearQuantizer(self.config.qconfig).is_data_free()
```

- 正常情况下 `per_token` 量化为 data-free，`is_data_free()` 返回 `True`，管线跳过 forward pass
- debug 模式下返回 `False`，管线加载校准数据执行 forward pass，从而触发 `LinearQuantizer.forward()` 中的激活值记录
- 这增加了少量时间开销（一次校准 forward），但**不会改变量化结果**（`per_token` 量化器仍按逐 token 方式计算 min/max）

---

## 6. 分析脚本详细说明

### 6.1 处理流程

```
加载 debug_info.json
  → 按 name 聚合去重（同名层取均值）
  → 按 |max|(float) 降序排列
  → 终端输出 Top 10
  → 生成 range_weight.png / range_activation.png
```

### 6.2 注意事项

- 若 `debug_info.json` 中某层缺少 `float_distribution` 或 `quant_distribution`，该层会被跳过
- 图表仅绘制 float/quant 的 [min, max] 值域范围，不绘制误差信息
- 如果权重值域远超激活值（如权重 max = 1808，激活值 max = 2.3），说明该层存在极端离群值，可能需要 `iter_smooth` 处理

---

## 7. 常见问题

### Q: debug 模式会影响量化速度吗？

A: 有少量影响。debug 模式强制跑一次校准 forward（原本 data-free 量化解跳过这个步骤），额外时间 ≈ 模型一次 forward 的时间。

### Q: 为什么 `debug_info.json` 是空的 `{}`？

A: 常见原因：
1. 未传入 `--debug` 参数
2. 后端的 `quantize()` 未实现 `**kwargs` 兼容（已修复所有后端）
3. `build/lib/` 中代码未同步（需执行 `pip install -e .`）

### Q: 为什么激活值记录中有大量同名层？

A: 多条校准数据各产生一条记录，分析脚本已自动去重取均值。

### Q: 权重值域很大（如 1808）正常吗？

A: 正常。权重中存在少数极端离群值，此时需要 `iter_smooth` 或其他离群值抑制算法来处理。debug 数据可以帮助定位这些敏感层。
