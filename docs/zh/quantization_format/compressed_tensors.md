---
toc_depth: 3
---
# compressed_tensors 量化落盘格式

## 目录

- [概述](#概述)
- [YAML 配置](#yaml-配置)
- [导出产物结构](#导出产物结构)
- [端到端导出流程](#端到端导出流程)
  - [总体时序图](#总体时序图)
  - [阶段 0：配置解析与格式注册](#阶段-0配置解析与格式注册)
  - [阶段 1：实例化](#阶段-1实例化)
  - [阶段 2：prepare_export](#阶段-2prepare_export)
  - [阶段 3：逐层导出 postprocess](#阶段-3逐层导出-postprocess)
  - [阶段 4：finalize_export](#阶段-4finalize_export)
  - [quantization_config 推导流程](#quantization_config-推导流程)
  - [数据流总览](#数据流总览)
- [QIR 模块映射](#qir-模块映射)
- [Safetensors 张量命名规范](#safetensors-张量命名规范)
- [config.json / quantization_config 字段说明](#configjson--quantization_config-字段说明)
- [与 ascendv1_saver 对比](#与-ascendv1_saver-对比)
- [限制与注意事项](#限制与注意事项)
- [关键源码索引](#关键源码索引)

## 概述

`compressed_tensors` 是 msModelSlim V1 框架提供的一种量化模型落盘格式，输出结构与 [vLLM compressed-tensors](https://github.com/vllm-project/compressed-tensors) 生态对齐，便于在 vLLM 等推理框架中直接加载量化权重。

实现类为 `CompressedTensorsQuantFormat`（[`msmodelslim/format/compressed_tensors_format/compressed_tensors.py`](../../../msmodelslim/format/compressed_tensors_format/compressed_tensors.py)），是 V1 框架中**唯一**继承 `QuantFormatBase` 的落盘格式实现，遵循 [`IFormat`](../../../msmodelslim/format/interface.py) 三段式协议：

| 阶段 | 接口方法 | 触发时机 |
|------|----------|----------|
| 准备 | `prepare_export()` | Runner `pre_run()` |
| 逐层写盘 | `process_module_tensors(prefix, module)` | Runner 循环 `postprocess()` |
| 收尾 | `finalize_export(model)` | Runner `post_run()` |

与 `ascendv1_saver` / `mindie_format_saver` 不同，`compressed_tensors` 走新的 `QuantSaveProcessor` + `IFormat` 架构，由 [`ModelslimV1QuantService._build_save_processor_config`](../../../msmodelslim/core/quant_service/modelslim_v1/quant_service.py) 路由到 `QuantSaveProcessorConfig(type="saver", format=CompressedTensorsQuantFormatConfig(...))`，而非旧版 Saver 路径。

模块遍历、HookIR 转换、WrapperIR 处理逻辑位于基类 [`QuantFormatBase`](../../../msmodelslim/format/base.py)；`CompressedTensorsQuantFormat` 负责 safetensors 写盘 handler 与 `config.json` 元数据写入。

## YAML 配置

在量化 YAML 的 `spec.save` 中指定：

```yaml
apiversion: modelslim_v1

spec:
  process:
    - type: "linear_quant"
      qconfig:
        act:
          scope: "per_tensor"   # W8A8 静态
          dtype: "int8"
          symmetric: False
          method: "minmax"
        weight:
          scope: "per_channel"
          dtype: "int8"
          symmetric: True
          method: "minmax"
      include: ["*"]

  save:
    - type: "compressed_tensors"   # 保存器类型：compressed-tensors 格式
      part_file_size: 4            # 分片文件大小（GB），默认 4
```

**字段说明**：

| 字段名 | 作用 | 说明 |
|--------|------|------|
| type | 保存器类型标识 | 固定值 `"compressed_tensors"` |
| part_file_size | 分片文件大小 | 单位为 GB，默认 `4`；大于 0 时使用 `BufferedSafetensorsWriter` 生成 `model-00001-of-0000N.safetensors`；设为 0 或负数则输出单个 `model.safetensors` |

## 导出产物结构

量化完成后，`save_path` 目录大致如下：

```text
save_path/
├── config.json                          # 含 quantization_config 字段
├── model-00001-of-00003.safetensors     # 分片权重（part_file_size > 0 时）
├── model-00002-of-00003.safetensors
├── model-00003-of-00003.safetensors
├── tokenizer.json                       # 从源模型复制的 HuggingFace 附属文件
├── tokenizer_config.json
├── special_tokens_map.json
└── ...                                  # 其他 .json / .py / .txt / .jinja 文件
```

## 端到端导出流程

### 总体时序图

以下时序图展示从 YAML 配置到最终落盘的全链路：

```mermaid
sequenceDiagram
    participant YAML as YAML_spec.save
    participant QS as ModelslimV1QuantService
    participant Runner as GeneratedRunner
    participant SP as QuantSaveProcessor
    participant CT as CompressedTensorsQuantFormat
    participant Base as QuantFormatBase
    participant ST as SafetensorsWriter
    participant QC as QuantizationConfig

    YAML->>QS: type=compressed_tensors, part_file_size
    QS->>QS: parse_format_config → CompressedTensorsQuantFormatConfig
    QS->>SP: QuantSaveProcessorConfig + save_directory
    SP->>CT: create_quant_format(config, ExportContext, writers)

    Note over CT: __init__: processed_modules={}, handler_map

    Runner->>SP: pre_run()
    SP->>CT: prepare_export()
    CT->>ST: create_safetensors_writer(part_file_size, dir, "model")

    loop 逐层 make_progress
        Runner->>SP: postprocess(BatchProcessRequest)
        SP->>SP: _convert_hookir_to_wrapper(module)
        SP->>CT: process_module_tensors(prefix, module)
        CT->>Base: super().process_module_tensors
        Base->>Base: HookIR→WrapperIR, named_modules DFS
        Base->>CT: handler(prefix, module)
        CT->>ST: safetensors_writer.write(key, tensor)
    end

    Runner->>SP: post_run()
    SP->>CT: finalize_export(model)
    CT->>CT: _copy_hf_files(source → save_dir)
    CT->>QC: QuantizationConfig.from_model(model)
    CT->>CT: 写入 config.json[quantization_config]
    CT->>Base: super().finalize_export(model)
    Base->>ST: close() → flush safetensors
```

### 阶段 0：配置解析与格式注册

| 步骤 | 源码位置 | 说明 |
|------|----------|------|
| YAML 解析 | `msmodelslim/format/registry.py` → `parse_format_config` | Pydantic tagged union，根据 `type: compressed_tensors` 判别为 `CompressedTensorsQuantFormatConfig` |
| 工厂注册 | `QuantFormatFactory.install` | 启动时将 `(CompressedTensorsQuantFormatConfig, CompressedTensorsQuantFormat)` 绑定到 `_REGISTRY` |
| Save 配置二次解析 | `msmodelslim/processor/save/registry.py` → `parse_save_config` | `QuantSaveProcessorConfig` 校验时再次解析 format dict |
| 路由到 Processor | `msmodelslim/core/quant_service/modelslim_v1/quant_service.py` → `_build_save_processor_config` | 非 `ascendv1_saver` / `mindie_format_saver` 时，构造 `QuantSaveProcessorConfig(type="saver", format=...)` |

### 阶段 1：实例化

**做什么**：组装导出上下文，创建格式对象，但**尚未**打开 IO writer。

```mermaid
sequenceDiagram
    participant SP as QuantSaveProcessor
    participant Reg as create_quant_format
    participant CT as CompressedTensorsQuantFormat
    participant Base as QuantFormatBase

    SP->>SP: ExportContext(save_directory, source_model_path)
    SP->>Reg: config + ctx + Default*WriterCreator
    Reg->>CT: format_cls(config, ctx, json_infra, safetensors_infra)
    CT->>Base: super().__init__
    Base->>Base: processed_modules = set()
    Base->>CT: build_module_handler_map()
    Base->>Base: _module_handler_map = handler 映射表
```

`QuantSaveProcessor.__init__` 执行：

1. 构造 `ExportContext`：包含 `save_directory`（输出路径）和 `source_model_path`（源模型路径，来自 adapter）
2. 调用 `create_quant_format` 实例化 `CompressedTensorsQuantFormat`
3. 注入 writer 基础设施：`DefaultJsonExportWriterCreator`、`DefaultSafetensorsExportWriterCreator`

`CompressedTensorsQuantFormat.__init__` 调用 `super().__init__`，在基类中完成：

- `processed_modules = set()` — 跨多次 postprocess 的去重 memo（同时作为 `named_modules` 的 DFS memo）
- `_module_handler_map` — 由子类 `build_module_handler_map()` 构建（见 [QIR 模块映射](#qir-模块映射)）

### 阶段 2：prepare_export

**做什么**：初始化 safetensors 写入器，为后续逐层 `write` 做准备。

Runner 在 `pre_run()` 阶段调用 `CompressedTensorsQuantFormat.prepare_export()`：

1. 检查 `_safetensors_writer_creator_infra` 是否配置；缺失则 **warning 并跳过**（后续 handler 调用会因 `safetensors_writer` 未定义而失败）
2. 读取 `part_file_size`（默认 4）
3. 调用 [`DefaultSafetensorsExportWriterCreator.create_safetensors_writer`](../../../msmodelslim/infra/io/default_safetensors_export_writer_creator.py)（文件前缀 `"model"`）：
   - `part_file_size > 0` → `BufferedSafetensorsWriter`（分片，产出 `model-00001-of-0000N.safetensors`）
   - 否则 → [`SafetensorsWriter`](../../../msmodelslim/infra/io/safetensors_writer.py)（单文件，内存缓冲，`close()` 时 `save_file`）

**分布式**：`support_distributed() → False`，不支持多 rank 分片合并。

### 阶段 3：逐层导出 postprocess

**做什么**：Runner 按 model adapter 的 visit 顺序，对每个 layer/block 调用 `postprocess`，将该子树内所有模块的张量写入 safetensors。

Runner（[`generated_runner.py`](../../../msmodelslim/core/runner/generated_runner.py)）调度：`pre_run` → 循环 `make_progress`（preprocess / process / postprocess）→ `post_run`。

`QuantSaveProcessor.postprocess` 调用：

```python
_convert_hookir_to_wrapper(module)          # processor 层
self._format.process_module_tensors(prefix, module)
```

`CompressedTensorsQuantFormat.process_module_tensors` 委托给 `super().process_module_tensors`，实际逻辑在基类 `QuantFormatBase` 中。

以下为模块级写盘时序：

```mermaid
sequenceDiagram
    participant Base as QuantFormatBase
    participant CT as CompressedTensorsQuantFormat
    participant H as ModuleHandler
    participant ST as SafetensorsWriter

    Base->>Base: _convert_hookir_to_wrapper(module)
    Note over Base: 与 processor 层重复调用，幂等

    loop named_modules(memo=processed_modules, prefix=prefix)
        Base->>Base: _process_module_maybe_wrapper_ir(name, sub)
        alt sub is WrapperIR
            Base->>Base: _on_wrapper_ir
            Note over Base: 非 atomic: 先 wrapped_module 再 wrapper<br/>atomic: 仅 wrapper
        else 普通模块
            Base->>Base: _process_module
        end
        Base->>Base: type(module) in handler_map?
        alt 命中 QIR/Linear
            Base->>H: handler(prefix, module)
        else 未命中
            Base->>CT: on_float_module(prefix, module)
        end
        H->>ST: write(prefix + ".weight", ...)
        Base->>Base: processed_modules.add(module)
    end
```

**逐层导出要点**：

- **HookIR → WrapperIR**（`QuantFormatBase._convert_hookir_to_wrapper`）：扫描 `_forward_pre_hooks` 中的 `HookIR`，替换为 `WrapperIR`；当前在 processor 和 base 各调用一次（冗余但无害）
- **`processed_modules` 双重用途**：既是 `named_modules` 的 DFS memo（已 visit 的子模块不再 yield），又是跨多次 `postprocess` 的全局去重集合
- **`CompressedTensorsQuantFormat.process_module_tensors`** 仅调用 `super()`；注释说明 `named_modules(memo=...)` 会在 yield 前写入 memo，子类未做额外修复
- **WrapperIR 处理**（`_on_wrapper_ir`）：非 atomic 时先 `_process_module(wrapped_module)` 再 `_process_module(wrapper)`；atomic 时只处理 wrapper 自身
- **Handler 分发**（`_process_module`）：精确匹配 `type(module)` 查 handler map；子类实例不会走父类 handler（例如 `W8A8StaticFakeQuantLinear` 不会误走 `nn.Linear`）；未命中则调用 `on_float_module`（子类实现）

### 阶段 4：finalize_export

**做什么**：复制 HF 附属文件、反向推导并写入 `quantization_config`、关闭 safetensors writer。

Runner 在 `post_run()` 阶段调用 `finalize_export(model)`，按顺序执行：

```mermaid
sequenceDiagram
    participant CT as CompressedTensorsQuantFormat
    participant FS as 文件系统
    participant QC as QuantizationConfig
    participant Base as QuantFormatBase
    participant ST as SafetensorsWriter

    CT->>FS: _copy_hf_files(source_model_path)
    Note over FS: 复制 .json/.py/.txt/.jinja<br/>跳过 index.json

    CT->>FS: _ensure_config_json_exists
    Note over FS: 本地无则从 source 复制 config.json

    CT->>QC: _build_quantization_config(model)
    QC->>QC: from_model → to_quantization_config_dict()
    CT->>FS: json_safe_dump(config.json + quantization_config)

    CT->>Base: super().finalize_export(model)
    Base->>ST: close() flush 权重文件
```

| 步骤 | 方法 | 说明 |
|------|------|------|
| 1 | `_copy_hf_files` | 从 `ctx.source_model_path` 复制 HuggingFace 附属文件（`.json` / `.py` / `.txt` / `.jinja`，跳过 `index.json`），权限 `0600` |
| 2 | `_ensure_config_json_exists` | 输出目录无 `config.json` 时从源模型复制 |
| 3 | `_update_config_json` | 读取 `config.json`，调用 `QuantizationConfig.from_model` 反向推导并注入 `quantization_config` 字段后写回 |
| 4 | `super().finalize_export` | `safetensors_writer.close()`，flush 权重文件并释放 IO 资源 |

> **注意**：当前代码**没有**全模型补扫步骤（`_sweep_remaining_modules`）。逐层 postprocess 未覆盖的顶层 float 模块（如 embed、lm_head）是否被导出，取决于 model adapter 的 `generate_model_visit` 是否会 yield 包含这些模块的请求。

### quantization_config 推导流程

`finalize_export` 中写 `config.json` 时，`quantization_config` 字段由模型反向推导生成：

```mermaid
flowchart TD
    model[model.modules 全量扫描] --> groups[infer_config_groups]
    model --> ignore[infer_ignore]
    groups --> scheme[scheme_for_qir_module + apply_runtime_overrides]
    scheme --> dedup[按 scheme JSON 去重 → group_0, group_1...]
    groups --> rootFmt[infer_root_format]
    dedup --> QC[QuantizationConfig]
    ignore --> QC
    rootFmt --> QC
    QC --> dump[to_quantization_config_dict]
    dump --> json["config.json[quantization_config]"]
```

推导逻辑（[`quant_config_builder.py`](../../../msmodelslim/format/compressed_tensors_format/quantization/quant_config_builder.py) + [`quant_config.py`](../../../msmodelslim/format/compressed_tensors_format/quantization/quant_config.py)）：

1. **infer_config_groups**：遍历所有模块，对每个 QIR 量化层调用 `scheme_for_qir_module`（preset 见 [`quant_scheme.py`](../../../msmodelslim/format/compressed_tensors_format/quantization/quant_scheme.py) 的 `QIR_MODULE_PRESET_MAP`），按 scheme 内容去重后编为 `group_0`、`group_1` 等
2. **apply_runtime_overrides**：用模块上实际的 `w_scheme.symmetric`、`group_size`、`observer` 等覆盖 preset 静态默认值
3. **infer_ignore**：找出「与已量化 Linear 同类型但未量化」的 `nn.Linear`，压缩为正则 `re:...` 写入 `ignore`
4. **infer_root_format**：多 group format 不一致 → `mixed-precision`；否则取唯一 format
5. **to_quantization_config_dict**：附加 `version`（`compressed_tensors` 包版本）、`quant_method: compressed-tensors`、空 `sparsity_config` / `transform_config`

### 数据流总览

```mermaid
flowchart LR
    subgraph input [输入]
        QIRModel[量化后 QIR 模型]
        YAML[YAML save 配置]
        SrcHF[源 HF 模型目录]
    end

    subgraph runtime [运行时]
        SP[QuantSaveProcessor]
        CT[CompressedTensorsQuantFormat]
    end

    subgraph output [输出产物]
        STFiles["model*.safetensors"]
        ConfigJSON["config.json + quantization_config"]
        HFFiles[tokenizer 等附属文件]
    end

    YAML --> SP
    QIRModel --> SP
    SrcHF --> CT
    SP --> CT
    CT --> STFiles
    CT --> ConfigJSON
    CT --> HFFiles
```

## QIR 模块映射

当前 `CompressedTensorsQuantFormat` 支持的 QIR 模块与 handler 映射如下：

| QIR 模块类型 | Handler | QuantizationScheme Preset | 说明 |
|--------------|---------|---------------------------|------|
| `W8A8StaticFakeQuantLinear` | `on_w8a8_static` | `W8A8_STATIC` | 权重 per-channel int8 对称；激活 per-tensor int8 非对称（静态） |
| `W8A8DynamicPerChannelFakeQuantLinear` | `on_w8a8_dynamic_per_channel` | `W8A8_DYNAMIC` | 权重 per-channel int8 对称；激活 per-token int8 对称（动态） |
| `nn.Linear` | `on_float_linear` → `on_float_module` | — | 未量化的 Linear 层，以原始 dtype 写盘 |
| 其他未映射类型（如 `nn.Embedding`） | `on_float_module`（else 分支） | — | 精确类型未命中 handler map 时，由基类 `_process_module` 调用子类 `on_float_module` |
| `nn.Module` | `on_float_module` | — | handler map 中注册的兜底类型 |

**W8A8_STATIC preset 详情**（`quant_scheme.py`）：

- weights：`int8`，`strategy=channel`，`symmetric=True`，`dynamic=False`
- input_activations：`int8`，`strategy=tensor`，`symmetric=False`，`dynamic=False`
- format：`int-quantized`

**W8A8_DYNAMIC preset 详情**：

- weights：同 STATIC
- input_activations：`int8`，`strategy=token`，`symmetric=True`，`dynamic=True`
- format：`int-quantized`

## Safetensors 张量命名规范

张量 key 以模块在模型中的 `named_modules` 路径为前缀（如 `model.layers.0.self_attn.q_proj`）。

### W8A8 Static（`on_w8a8_static`）

| 张量 key | dtype | shape 说明 | 条件 |
|----------|-------|------------|------|
| `{prefix}.weight` | int8 | 与原始 weight 相同 | 必选 |
| `{prefix}.weight_scale` | float | `weight_scale.unsqueeze(1)`，per-channel | 必选 |
| `{prefix}.weight_zero_point` | 与 weight_offset 相同 | `weight_offset.unsqueeze(-1)` | 仅当 `weight_offset != 0` |
| `{prefix}.bias` | 原始 dtype | 与原始 bias 相同 | 模块有 bias 时 |
| `{prefix}.input_scale` | float32 | 与 input_scale 相同 | 静态激活量化 |
| `{prefix}.input_zero_point` | 原始 dtype | 与 input_offset 相同 | 仅当 `input_offset != 0` |

### W8A8 Dynamic（`on_w8a8_dynamic_per_channel`）

| 张量 key | dtype | shape 说明 | 条件 |
|----------|-------|------------|------|
| `{prefix}.weight` | int8 | 与原始 weight 相同 | 必选 |
| `{prefix}.weight_scale` | float | per-channel；1D 时 `unsqueeze(-1)` | 必选 |
| `{prefix}.weight_zero_point` | 与 weight_offset 相同 | 原始 shape | 仅当 `weight_offset != 0` |
| `{prefix}.bias` | 原始 dtype | 与原始 bias 相同 | 模块有 bias 时 |

> W8A8 Dynamic **不写** `input_scale` / `input_zero_point`，因为激活量化参数在推理时 per-token 动态计算。

### Float 模块（`on_float_module`）

对 `named_parameters(recurse=False)` 返回的每个直接参数，以 `{prefix}.{param_name}` 为 key 写入原始 dtype 张量。适用于 embedding、LayerNorm、未量化 Linear 等。

## config.json / quantization_config 字段说明

`config.json` 中新增（或更新）的 `quantization_config` 字段结构如下：

```json
{
  "version": "0.x.x",
  "quant_method": "compressed-tensors",
  "sparsity_config": {},
  "transform_config": {},
  "config_groups": {
    "group_0": {
      "targets": ["Linear"],
      "weights": { "num_bits": 8, "type": "int", "strategy": "channel", "symmetric": true, "dynamic": false },
      "input_activations": { "num_bits": 8, "type": "int", "strategy": "tensor", "symmetric": false, "dynamic": false },
      "format": "int-quantized"
    }
  },
  "format": "int-quantized",
  "quantization_status": "compressed",
  "ignore": ["re:model\\.layers\\.(?:0|1|2)\\.mlp\\.down_proj(?![.\\w])"]
}
```

| 字段 | 说明 |
|------|------|
| version | `compressed_tensors` Python 包版本号 |
| quant_method | 固定 `"compressed-tensors"` |
| sparsity_config | 稀疏配置，当前为空对象 `{}` |
| transform_config | 变换配置，当前为空对象 `{}` |
| config_groups | 按唯一量化方案分组的配置；key 为 `group_0`、`group_1` 等 |
| format | 根级压缩格式；多种 group format 时为 `"mixed-precision"` |
| quantization_status | 固定 `"compressed"`，表示已完成压缩导出 |
| ignore | 未量化但同类型模块的正则列表，前缀 `re:` 表示正则表达式 |
| kv_cache_scheme | KV cache 量化方案，当前不支持，不写入 |

## 与 ascendv1_saver 对比

| 维度 | compressed_tensors | ascendv1_saver |
|------|-------------------|----------------|
| 架构 | 新 `QuantSaveProcessor` + `IFormat` 协议 | 旧 `AutoSessionProcessor` Saver 路径 |
| 配置 type | `compressed_tensors` | `ascendv1_saver` |
| 输出格式 | HuggingFace safetensors + compressed-tensors config | AscendV1 专有格式 |
| 主要推理框架 | vLLM（compressed-tensors 生态） | MindIE、vLLM-Ascend、SGLang |
| quantization_config | 导出时从 QIR 模型反向推导写入 `config.json` | 格式自有元数据机制 |
| 分布式导出 | 不支持（`support_distributed() → False`） | 支持 |
| 实现类 | `CompressedTensorsQuantFormat` | 旧 Saver（无 `QuantFormatBase` 子类） |

## 限制与注意事项

1. **分布式导出不支持**：`support_distributed()` 返回 `False`，不会执行 `merge_ranks()`。
2. **KV cache 量化暂不支持**：`QuantizationConfig.from_model` 中 `kv_cache_scheme` 固定为 `None`。
3. **需存在 QIR 量化模块**：若模型中没有任何 QIR 量化层，`_build_quantization_config` 会抛出 `ValueError: No quantized QIR module found in model`。
4. **Safetensors writer 必须配置**：若 `_safetensors_writer_creator_infra` 为 `None`，权重导出会被跳过（仅告警）。
5. **当前 QIR 映射有限**：仅支持 `W8A8StaticFakeQuantLinear` 和 `W8A8DynamicPerChannelFakeQuantLinear` 两种量化 Linear；其他 QIR 类型需扩展 `quant_scheme.py` 中的 preset 映射。
6. **源模型路径建议提供**：`source_model_path` 用于复制 HuggingFace 附属文件和初始 `config.json`；缺失时需确保输出目录已有 `config.json`。
7. **无全模型补扫**：当前 `finalize_export` 不包含 `_sweep_remaining_modules`；顶层 float 模块的导出依赖 model adapter 的逐层 visit 是否覆盖。
8. **HookIR 转换重复调用**：processor 与 `QuantFormatBase.process_module_tensors` 均调用 `_convert_hookir_to_wrapper`，功能冗余但无害。
9. **finalize 顺序**：先写 `config.json`（含 `quantization_config`），再 `close()` safetensors；权重在 `close()` 时才 flush 到磁盘。

## 关键源码索引

| 职责 | 文件路径 |
|------|----------|
| 格式主类 | `msmodelslim/format/compressed_tensors_format/compressed_tensors.py` |
| 基类遍历 / HookIR / WrapperIR / handler 分发 | `msmodelslim/format/base.py` |
| 保存 Processor | `msmodelslim/processor/save/processor.py` |
| Runner 调度 | `msmodelslim/core/runner/generated_runner.py` |
| 注册与工厂 | `msmodelslim/format/registry.py`、`msmodelslim/processor/save/registry.py` |
| Service 路由 | `msmodelslim/core/quant_service/modelslim_v1/quant_service.py` |
| Scheme / QIR 映射 | `msmodelslim/format/compressed_tensors_format/quantization/quant_scheme.py` |
| 配置反向推导 | `msmodelslim/format/compressed_tensors_format/quantization/quant_config_builder.py` |
| QuantizationConfig 模型 | `msmodelslim/format/compressed_tensors_format/quantization/quant_config.py` |
| Safetensors 写入 | `msmodelslim/infra/io/default_safetensors_export_writer_creator.py` |
| IFormat 协议 | `msmodelslim/format/interface.py` |
