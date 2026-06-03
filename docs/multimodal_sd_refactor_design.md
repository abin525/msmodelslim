# 多模态生成量化重构设计文档

> 本文档描述 `multimodal_sd_modelslim_v1` 量化服务的重构目标、**当前已实现行为**与后续规划。实现以仓库 `msmodelslim` 为准（路径：`codes/sd_refactor/msmodelslim`）。

---

## 1. 背景与动机

### 1.1 原有问题

- YAML `dataset` 未进入 SD 校准链路，校准样本隐式来自 `model_config` 中的 `prompt` / `image`。
- `model_config` 字段过宽，推理工程参数与校准参数混杂，错误配置晚到推理仓才暴露。
- `run_calib_inference()` 职责过重（样本、generate、dump、args 耦合）。
- `wan2_2` 单体适配器内 t2v/i2v/ti2v 分支复杂，双专家量化依赖 `model_adapter.transformer` 隐式切换。
- 双专家场景共用同一份 `spec.process`，无法 per-expert 差异化（**尚未实现**，见 §8）。

### 1.2 重构目标

1. **YAML `dataset` 生效**，经 `dataset_loader` → `VlmCalibSample` → 校准推理。
2. **`inference_config` 收敛**推理参数，按场景适配器 schema 前置校验；迁移期兼容 `model_config`。
3. **场景与 `model_type` 一一对应**，Wan2.2 拆为 T2V / I2V / TI2V，不再用 YAML `task` 切换 pipeline。
4. **双专家对内子适配器**：`LayerWiseRunner` 按 expert 使用子适配器 + 独立 `quantization_context`。
5. **主仓兼容**：旧模型仍走 `LegacyMultimodalPipelineInterface`，不阻塞并行开发。

---

## 2. 实现状态总览

| 能力 | 状态 | 说明 |
|------|------|------|
| 双分支 `quant_process` | ✅ 已实现 | `LegacyMultimodalPipelineInterface` / `MultimodalPipelineInterface` 分发 |
| `spec.dataset` + `dataset_loader` | ✅ 重构路径 | `_quant_process` 中加载并 `handle_dataset` |
| `inference_config` + `resolve_inference_raw` | ✅ 已实现 | 与 `model_config` 互斥；旧字段 warning |
| `validate_inference_config` | ✅ 已实现 | 在 `quant_config.py`，非适配器 `build_inference_config` |
| `configure_runtime` | ✅ 已实现 | Wan2.2 / HunyuanVideo |
| `prepare_calib_data` | ✅ 已实现 | dump 逻辑下沉适配器，服务层不绑 pth 细节 |
| `inference_dump_calib_data` | ✅ 已实现 | 替代重构路径上的 `run_calib_inference` |
| `quantization_context` | ✅ 已实现 | 专家子适配器或场景适配器提供 |
| `get_expert_adapter` + 子适配器 | ✅ Wan2.2 / Hunyuan 单 expert | T2V/I2V 未绑定抛 `InvalidModelError`；TI2V `''` 可回退 `self` |
| Wan2.2 场景拆分 + 目录 | ✅ 已实现 | `t2v/`、`i2v/`、`ti2v/` 子包 + `base_model_adapter.py` |
| 旧 `wan2_2` 单体入口 | ✅ 保留 | `config.ini` → `wan2_2` → `model_adapter.py`（Legacy 路径） |
| `expert_process` per-expert 量化 | ⏳ 未实现 | 仍 `copy.copy(spec.process)` |
| 适配器侧 `build_inference_config` | ⏳ 未单独暴露 | 由 `validate_inference_config` 统一校验 |
| `normalize_calib_dataset` 独立接口名 | ⏳ 未使用 | 等价为 `handle_dataset` → `validate_calib_samples` |

### 2.1 模型与接口归属

| `model_type`（config.ini） | 接口 | 适配器路径 |
|---------------------------|------|------------|
| `Wan2.2-T2V-A14B` | `MultimodalPipelineInterface` | `model/wan2_2/t2v/model_adapter.py` |
| `Wan2.2-I2V-A14B` | 同上 | `model/wan2_2/i2v/model_adapter.py` |
| `Wan2.2-TI2V-5B` | 同上 | `model/wan2_2/ti2v/model_adapter.py` |
| `HunyuanVideo` | 同上 | `model/hunyuan_video/model_adapter.py` |
| `wan2_2` | `LegacyMultimodalPipelineInterface` | `model/wan2_2/model_adapter.py`（`Wan2Point2Adapter`） |
| `wan2_1`、`flux1`、`qwen_image_edit` 等 | Legacy | 各模型目录 `model_adapter.py`（MAIN 旧接口） |

---

## 3. 总体架构

```mermaid
flowchart TB
  YAML["YAML spec"] --> QCFG["MultimodalSDModelslimV1QuantConfig"]
  QCFG --> QS["MultimodalSDModelslimV1QuantService"]
  QS --> BR{"适配器类型?"}
  BR -->|Legacy| LEG["_quant_process_legacy"]
  BR -->|MultimodalPipeline| NEW["_quant_process"]
  NEW --> VIC["validate_inference_config"]
  NEW --> DL["DatasetLoaderInfra"]
  DL --> HD["handle_dataset / validate_calib_samples"]
  NEW --> PCR["prepare_calib_data"]
  PCR --> DUMP["inference_dump_calib_data"]
  NEW --> QME["quantize_multi_expert_models"]
  QME --> GEA["get_expert_adapter"]
  GEA --> RUN["LayerWiseRunner"]
  LEG --> OLD["set_model_args → load_pipeline → run_calib_inference"]
```

### 3.1 核心模块

| 模块 | 路径 | 职责 |
|------|------|------|
| 量化服务 | `core/quant_service/multimodal_sd_v1/quant_service.py` | 双分支编排、多专家量化循环 |
| 新流水线接口 | `pipeline_interface.py` → `MultimodalPipelineInterface` | 重构适配器契约 |
| 旧流水线接口 | `legacy_pipeline_interface.py` → `LegacyMultimodalPipelineInterface` | 主仓兼容契约 |
| 配置 | `quant_config.py` | `MultimodalSDConfig`、`validate_inference_config` |
| Wan2.2 基类 | `model/wan2_2/base_model_adapter.py` | 场景公共逻辑 + argv 桥接 |
| Wan2.2 子适配器 | `model/wan2_2/expert_sub_adapter.py` | per-expert Runner 代理 |

---

## 4. 量化服务：双分支编排

### 4.1 重构路径 `_quant_process`

**适用**：实现 `MultimodalPipelineInterface` 的适配器（Wan2.2 三场景、HunyuanVideo）。

**调用顺序**（与 `pipeline_interface.py` 注释一致）：

```
validate_inference_config(model_adapter, sd_config)
  → configure_runtime(inference_config)
  → init_model(device)
  → dataset_loader.get_dataset_by_name(spec.dataset)
  → handle_dataset(raw_dataset)
  → prepare_calib_data(models, dump_config, save_path, dataset, inference_config)
  → quantize_multi_expert_models(...)
```

要点：

- **推理配置校验集中在服务层**：`validate_inference_config()` 调用 `model_adapter.get_inference_config_class().model_validate(raw)`，适配器不实现 `build_inference_config()`。
- **校准 dump 格式由适配器决定**：`prepare_calib_data` 内部可调用 `load_cached_data_for_models`，`quant_service` 不硬编码 `.pth` 路径规则。
- **`enable_dump=False`**：由适配器/调用链处理；重构路径不再在 `quant_service` 里 `input()` 交互（Legacy 路径仍保留交互）。

### 4.2 主仓兼容路径 `_quant_process_legacy`

**适用**：`LegacyMultimodalPipelineInterface`（`wan2_1`、`flux1`、`qwen_image_edit`、旧 `wan2_2` 等）。

```
set_model_args(model_config)
  → load_pipeline()
  → init_model(device)
  → load_cached_data_for_models(generate_func=run_calib_inference, ...)  # 服务层拼 pth 路径
  → quantize_multi_expert_models_legacy(...)  # transformer 切换 + apply_quantization
```

### 4.3 多专家量化

#### 重构路径 `_quantize_multi_expert_models`

```python
for expert_name, expert_model in models.items():
    expert_adapter = model_adapter.get_expert_adapter(expert_name)
    runner = LayerWiseRunner(adapter=expert_adapter)
    with expert_adapter.quantization_context():
        runner.run(calib_data=calib_data[expert_name], device=device, model=expert_model)
```

- **不再依赖** `model_adapter.transformer = expert_model`。
- **当前限制**：`final_process_cfg = copy.copy(quant_config.spec.process)`，所有 expert 共用同一套 process（§8 规划 `expert_process`）。

#### Legacy 路径 `_quantize_multi_expert_models_legacy`

- `model_adapter.transformer = expert_model`
- `LayerWiseRunner(adapter=model_adapter)`（场景适配器本身）
- `apply_quantization(partial(runner.run, ...))`

---

## 5. 配置与 `inference_config`

### 5.1 `MultimodalSDConfig`

```python
class MultimodalSDConfig(BaseModel):
    dump_config: DumpConfig
    inference_config: Optional[Dict[str, Any]] = None
    # model_extra 迁移期可含 model_config（与 inference_config 互斥）
```

**`resolve_inference_raw()` 规则**：

1. 优先 `inference_config` 字段。
2. 否则读 `model_extra["inference_config"]`。
3. 否则读 `model_extra["model_config"]` 并 **warning**（deprecated）。
4. `inference_config` 与 `model_config` **同时存在则报错**。

### 5.2 校验入口

```python
def validate_inference_config(
    model_adapter: MultimodalPipelineInterface,
    sd_config: MultimodalSDConfig,
) -> BaseModel:
    raw = sd_config.resolve_inference_raw()
    return model_adapter.get_inference_config_class().model_validate(raw)
```

各场景在嵌套类中声明 `InferenceConfig`（`extra="forbid"`），例如 `Wan2_2T2VInferenceConfig`、`HunyuanVideoInferenceConfig`。

### 5.3 推荐 YAML（重构路径）

```yaml
spec:
  model_type: Wan2.2-I2V-A14B
  dataset: wan2_2_i2v_calib.jsonl
  process:
    - type: linear_quant
      # ...
  multimodal_sd_config:
    dump_config:
      enable_dump: true
      capture_mode: args
      dump_data_dir: ""
    inference_config:
      size: "1280*720"
      frame_num: 81
      sample_steps: 40
      sample_guide_scale: 3.5   # 仅标量 float，见 §6.3
      base_seed: 42
```

**dataset JSONL**（`VlmCalibSample`）：

```jsonl
{"text": "A cat on the beach.", "image": "examples/i2v_input.JPG"}
```

---

## 6. Wan2.2 实现设计

### 6.1 目录结构（当前）

```
model/wan2_2/
├── base_model_adapter.py      # Wan2_2BaseModelAdapter（不可直接实例化）
├── expert_sub_adapter.py      # Wan2_2ExpertSubAdapter / Low / High
├── constants.py               # TASK_TYPES, DUAL_EXPERT_SCENE_TASKS, DEFAULT_SIZE, ...
├── model_adapter.py           # Wan2Point2Adapter（Legacy，wan2_2 入口）
├── loader.py                  # Wan2_2AdapterLoader
├── t2v/
│   ├── model_adapter.py       # Wan2_2T2VModelAdapter
│   └── loader.py              # Wan2_2T2VAdapterLoader
├── i2v/
│   ├── model_adapter.py       # Wan2_2I2VModelAdapter
│   └── loader.py
└── ti2v/
    ├── model_adapter.py       # Wan2_2TI2VModelAdapter
    └── loader.py
```

**config.ini 入口**：

```
wan2_2      → model.wan2_2.loader:Wan2_2AdapterLoader          # Legacy
wan2_2_t2v  → model.wan2_2.t2v.loader:Wan2_2T2VAdapterLoader
wan2_2_i2v  → model.wan2_2.i2v.loader:Wan2_2I2VAdapterLoader
wan2_2_ti2v → model.wan2_2.ti2v.loader:Wan2_2TI2VAdapterLoader
```

### 6.2 场景与子适配器

| 场景 | `scene_task` | `init_model()` 返回 | 子适配器 |
|------|--------------|---------------------|----------|
| T2V | `t2v-A14B` | `low_noise_model`, `high_noise_model` | `Wan2_2LowNoiseSubAdapter`, `Wan2_2HighNoiseSubAdapter` |
| I2V | `i2v-A14B` | 同上 | 同上 |
| TI2V | `ti2v-5B` | `{"": transformer}` | `Wan2_2ExpertSubAdapter` |

**`get_expert_adapter` 行为**（`base_model_adapter.py`）：

- **T2V/I2V**（`DUAL_EXPERT_SCENE_TASKS`）：未绑定子适配器 → `InvalidModelError`（禁止回退父适配器，避免错误的双专家 `quantization_context`）。
- **TI2V**：仅 `expert_name == ""` 且未绑定时可回退 `self`；其它名称报错。

### 6.3 `configure_runtime` 与推理侧 CLI 对齐

原则：**与 Wan2.2 `generate.py` CLI 一致**，不通过 YAML 表达 CLI 不支持的语义。

1. `inference_config.model_dump(exclude_none=True)` → `_namespace_to_argv` → `_parse_args_from_generate`（`sys.argv` 模拟）。
2. **`_namespace_to_argv`**：标量、bool、`offload_model` 转 argv；**tuple/list/dict 跳过**。
3. **`sample_guide_scale`**：
   - 推理仓 CLI：`--sample_guide_scale` 为 `type=float`；未传时 `_validate_args` 从 `WAN_CONFIGS` 回填 **tuple**（如 T2V `(3.0, 4.0)`）。
   - Pipeline `generate(guide_scale=...)` 虽支持 tuple，但量化配置 **仅允许 YAML 写标量 float**；写二元组在 schema 阶段拒绝。
   - 省略 `sample_guide_scale` → 不传 CLI → 使用 `WAN_CONFIGS` 默认（与直接跑推理不传参一致）。

### 6.4 校准样本校验

| 场景 | `validate_calib_samples` 规则 |
|------|------------------------------|
| T2V | `text` 非空；禁止 `image` |
| I2V | `text`、`image` 路径均非空 |
| TI2V | `text` 非空；`image` 可选（无图走 T2V 分支，有图走 I2V 分支） |

入口：`handle_dataset` → `validate_calib_samples`。

### 6.5 关键方法映射（相对原设计）

| 原设计名称 | 当前实现 |
|------------|----------|
| `build_inference_config` | `validate_inference_config`（quant_config） |
| `run_calib_inference(dataset, config)` | `inference_dump_calib_data(dataset, inference_config)` |
| `normalize_calib_dataset` | `handle_dataset` + `validate_calib_samples` |
| `load_pipeline` | 合入 `init_model` → `_load_pipeline` |
| `apply_quantization` | `quantization_context` + `runner.run`（重构路径） |

### 6.6 类图（当前）

```mermaid
classDiagram
  class MultimodalPipelineInterface
  class Wan2_2BaseModelAdapter
  class Wan2_2T2VModelAdapter
  class Wan2_2I2VModelAdapter
  class Wan2_2TI2VModelAdapter
  class Wan2_2ExpertSubAdapter
  class Wan2_2LowNoiseSubAdapter
  class Wan2_2HighNoiseSubAdapter
  MultimodalPipelineInterface <|.. Wan2_2BaseModelAdapter
  Wan2_2BaseModelAdapter <|-- Wan2_2T2VModelAdapter
  Wan2_2BaseModelAdapter <|-- Wan2_2I2VModelAdapter
  Wan2_2BaseModelAdapter <|-- Wan2_2TI2VModelAdapter
  Wan2_2ExpertSubAdapter <|-- Wan2_2LowNoiseSubAdapter
  Wan2_2ExpertSubAdapter <|-- Wan2_2HighNoiseSubAdapter
  Wan2_2T2VModelAdapter o-- Wan2_2LowNoiseSubAdapter : _bind_expert_sub_adapters
  Wan2_2T2VModelAdapter o-- Wan2_2HighNoiseSubAdapter
```

---

## 7. HunyuanVideo 实现设计

单 DiT，`init_model()` 返回 `{"": transformer}`；实现 `MultimodalPipelineInterface`，无 expert 子类拆分。

**CLI 桥接**（`hyvideo.config.parse_args`）：

- `video_size` 在 `HYVIDEO_CLI_LIST_FIELDS` 中，对应 `--video-size H W`（`nargs="+"`），list/tuple **会**展开到 argv。
- 其它 list/tuple/dict **跳过**，与推理 CLI 能力一致。

**`HunyuanVideoInferenceConfig` 字段示例**：`model_resolution`、`video_size`、`video_length`、`infer_steps`、`cfg_scale`、`embedded_cfg_scale`、`flow_shift` 等。

---

## 8. 待实现能力（后续迭代）

### 8.1 `expert_process`（功能点 10）

**现状**：所有 expert 共用 `spec.process`。

**规划**：在 `MultimodalSDConfig` 增加 `expert_process: dict[str, ExpertQuantOverride]`，服务层 `resolve_process_for_expert(quant_config, expert_name)`：

- 未配置的 expert → 使用 `spec.process`。
- 已配置的 expert → **完全替换**该 expert 的 process（避免 merge 歧义）。
- key 必须是 `init_model()` 返回 key 的子集；TI2V 禁止 `low_noise_model` / `high_noise_model`。

### 8.2 其它可选增强

- Legacy `wan2_2` 弃用告警并文档引导至三场景 `model_type`。
- `enable_dump=False` 时 Legacy 路径去掉 `input()`，与重构路径策略统一。
- 更细的 `inference_config` 范围校验（`frame_num`、`size` 与 `WAN_CONFIGS` 联动）。

---

## 9. 时序：重构路径 dump + 量化

```mermaid
sequenceDiagram
  participant QS as QuantService
  participant DL as DatasetLoader
  participant AD as SceneAdapter
  participant SUB as ExpertSubAdapter
  participant PIPE as Wan Pipeline
  participant RUN as LayerWiseRunner

  QS->>AD: validate_inference_config + configure_runtime
  QS->>AD: init_model
  AD-->>QS: models dict
  QS->>DL: get_dataset_by_name
  QS->>AD: handle_dataset
  QS->>AD: prepare_calib_data
  AD->>AD: inference_dump_calib_data
  AD->>PIPE: generate (per sample)
  PIPE-->>QS: calib pth per expert

  loop each expert_name
    QS->>AD: get_expert_adapter(expert_name)
    AD-->>SUB: ExpertSubAdapter
    QS->>RUN: LayerWiseRunner(adapter=SUB)
    QS->>SUB: quantization_context()
    RUN->>RUN: run(model, calib_data[expert])
  end
```

---

## 10. 接口契约（重构路径）

| 方法 | 实现位置 | 说明 |
|------|----------|------|
| `get_inference_config_class()` | 各场景 adapter | 返回嵌套 `InferenceConfig` 类 |
| `configure_runtime(inference_config)` | 基类 / Hunyuan | argv 桥接 + `model_args` |
| `handle_dataset(dataset)` | 基类 | → `validate_calib_samples` |
| `init_model(device)` | 场景子类 | 加载 pipeline，绑定子适配器 |
| `prepare_calib_data(...)` | 基类 / Hunyuan | dump/cache，返回 `{expert_name: tensor}` |
| `inference_dump_calib_data(dataset, inference_config)` | 场景子类 | 浮点推理写 calib |
| `quantization_context()` | 场景或子适配器 | T2V/I2V 子适配器委托 `_quantization_context_with_no_sync` |
| `get_expert_adapter(expert_name)` | Wan2.2 基类 | §6.2 规则 |
| `generate_model_forward/visit` | 基类 + 子适配器 | 子适配器委托父适配器 |

**已移除 / 未使用的重构接口**：

- 适配器层 `build_inference_config`（由 `validate_inference_config` 替代）。
- `configure_process_for_expert`（已删除；per-expert process 将走配置层 §8.1）。

---

## 11. DFx

### 11.1 安全与校验

| 风险 | 看护 |
|------|------|
| 路径 | dataset、`image` 走安全路径策略（适配器/loader） |
| 配置注入 | `InferenceConfig` 默认 `extra="forbid"` |
| 场景错配 | `task` 与 `model_type` 不一致时 schema 拒绝（兼容字段 `task` 仅允许与 `scene_task` 相同） |
| 专家错配 | T2V/I2V `get_expert_adapter` 未绑定即失败 |
| CLI 语义漂移 | `sample_guide_scale` 仅 float；与 `generate.py` 一致 |
| 依赖缺失 | `_check_import_dependency` 明确 ImportError 文案 |

### 11.2 兼容性

- `model_config` 只读 + deprecated warning；与 `inference_config` 互斥。
- `wan2_2` 旧入口保留，行为与 MAIN 一致（Legacy）。
- 新场景使用 `Wan2.2-T2V-A14B` 等 `model_type`，不复用单体 `wan2_2` 做新功能开发。

---

## 12. 测试

### 12.1 已实现单测（示例路径）

| 用例文件 | 覆盖点 |
|----------|--------|
| `test/cases/core/quant_service/multimodal_sd_quant/test_multimodal_sd_quant_service.py` | 双分支、`prepare_calib_data`、`get_expert_adapter` |
| `test/cases/core/quant_service/multimodal_sd_quant/test_pipeline_interface.py` | 接口契约 |
| `test/cases/model/wan2_2/test_inference_config.py` | `validate_inference_config`、task/字段校验 |
| `test/cases/model/wan2_2/test_base_model_adapter_argv.py` | `_namespace_to_argv`、CLI 对齐 |
| `test/cases/model/wan2_2/test_get_expert_adapter.py` | 双专家报错、TI2V 回退 |
| `test/cases/model/wan2_2/test_expert_sub_adapter.py` | QuaRot / FA3 接口 |
| `test/cases/model/hunyuan_video/test_namespace_to_argv.py` | `video_size` CLI 展开 |

### 12.2 待补充（与 §8 对应）

- `test_resolve_process_per_expert` / `test_expert_process_unknown_key_raises`
- Legacy → 场景 `model_type` 迁移 E2E

---

## 13. 附录：原功能点分解对照

| 序号 | 原功能点 | 当前状态 |
|------|----------|----------|
| 1 | SD 校准数据加载生效 | ✅ 重构路径 |
| 2 | `inference_config` 收敛 | ✅ + `model_config` 兼容 |
| 3 | 适配器参数 schema | ✅ 嵌套 InferenceConfig |
| 4 | `run_calib_inference` 入参化 | ✅ `inference_dump_calib_data` + dataset |
| 5 | `set_model_args` 调整 | ✅ `configure_runtime`（Legacy 仍 `set_model_args`） |
| 6 | `apply_quantization` 收敛 | ✅ `quantization_context`（重构）；Legacy 保留 |
| 7 | `load_pipeline` 合入 `init_model` | ✅ 重构路径 |
| 8 | Wan2.2 场景拆分 | ✅ t2v/i2v/ti2v 子目录 |
| 9 | expert 子适配器 | ✅ |
| 10 | per-expert `expert_process` | ⏳ |
| 11 | `get_expert_adapter` | ✅ 严格模式 |
| 12 | 异常前置校验 | ✅ 部分（持续加强） |

---

*文档维护：重构合入时同步更新 §2 实现状态表与 §6/§7 路径说明。*
