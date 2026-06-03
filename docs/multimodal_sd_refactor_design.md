# 多模态生成量化重构需求设计文档

## 1. 需求概述

当前 `multimodal_sd_modelslim_v1` 量化服务已支持 Wan2.1、Wan2.2、HunyuanVideo、Qwen-Image-Edit 等多模态生成模型，但校准数据、推理参数、pipeline 生命周期与任务适配器边界仍耦合在模型适配器内部，导致以下问题：

- YAML 中 `dataset` 字段未参与 SD 校准链路，`handle_dataset()` 直接返回入参，实际校准数据仍来自 `model_config` 中的 `prompt`、`image` 等推理参数。
- `model_config` 同时承载模型加载参数、推理工程参数、并行/cache 参数和校准生成参数，字段过宽，错误配置容易进入推理仓深处才暴露。
- `run_calib_inference()` 同时读取适配器内部 `model_args`、组织校准样本、调用模型 generate、触发 dump，职责偏重且难以测试。
- `apply_quantization()` 只是对 Runner 执行增加上下文包装；`load_pipeline()` 只是 `_load_pipeline()` 的薄包装，接口层级偏厚。
- `wan2_2` 将 i2v/t2v/ti2v 三个任务场景融合在一个适配器中，分支复杂，后续新增任务或修改参数校验时容易引入回归。
- Wan2.2 等双专家场景（`low_noise_model` / `high_noise_model`）虽在 `quantize_multi_expert_models()` 中按 expert 分别量化，但各 expert 共用同一份 `spec.process`，无法为 low/high 配置不同的量化策略；场景 adapter 内又通过 `self.transformer` 等隐式状态驱动 Runner，职责边界不清。

本需求目标是重构多模态生成量化的校准输入与适配器接口，使 YAML 中的校准数据配置生效，缩小用户可配置推理参数范围，降低新模型和新任务适配的非功能性代码成本，并增强用户自定义推理参数错误配置的前置校验能力。

**实现说明（与代码对齐）**：重构主路径已落地于 Wan2.2 三场景（T2V/I2V/TI2V）、HunyuanVideo；主仓其余 SD 模型仍走 Legacy 接口并行演进。`expert_process` 按 expert 覆盖量化配置仍为待实现项（见功能点 10、§4.1.8）。

---

## 2. 需求上下文

需求涉及 msModelSlim 内部以下模块：

| 模块 | 路径 | 职责 |
|------|------|------|
| SD 量化服务 | `core/quant_service/multimodal_sd_v1/quant_service.py` | 解析量化配置、双分支编排、dump、Runner 量化 |
| 量化配置 | `core/quant_service/multimodal_sd_v1/quant_config.py` | `MultimodalSDConfig`、`validate_inference_config` |
| 新流水线接口 | `core/quant_service/multimodal_sd_v1/pipeline_interface.py` | `MultimodalPipelineInterface`（重构适配器） |
| 旧流水线接口 | `core/quant_service/multimodal_sd_v1/legacy_pipeline_interface.py` | `LegacyMultimodalPipelineInterface`（主仓兼容） |
| Wan2.2 场景适配器 | `model/wan2_2/base_model_adapter.py`、`t2v/`、`i2v/`、`ti2v/` | 场景公共逻辑与子类 |
| Wan2.2 专家子适配器 | `model/wan2_2/expert_sub_adapter.py` | 对内、不注册 `model_type` |
| HunyuanVideo | `model/hunyuan_video/model_adapter.py` | 单 DiT 重构适配器 |
| 旧 Wan2.2 单体 | `model/wan2_2/model_adapter.py` | `Wan2Point2Adapter`，Legacy 入口 |
| 其它 SD 模型 | `wan2_1`、`flux1`、`qwen_image_edit` 等 | Legacy `model_adapter.py` |
| 数据集 | `infra/*dataset_loader*` | `get_dataset_by_name()` |
| 用户配置 | `lab_practice/*/*.yaml`、`config/config.ini` | `model_type`、`dataset`、`inference_config` |

外部依赖：

- **Wan2.2 推理仓**（`generate.py`、`wan.WanT2V` / `WanI2V` / `WanTI2V`）：pipeline、generate、`WAN_CONFIGS` 默认值；CLI `--sample_guide_scale` 为标量 float。
- **HunyuanVideo 推理仓**（`hyvideo.config.parse_args`）：`--video-size` 等为 `nargs="+"`。
- **MindIE SD** 等其它推理工程（Legacy 路径）。
- **PyTorch / NPU**：校准推理与 `LayerWiseRunner`。

重构后核心关系：

```mermaid
flowchart LR
  YAML["YAML spec"] --> QCFG["MultimodalSDModelslimV1QuantConfig"]
  QCFG --> QS["MultimodalSDQuantService"]
  QS --> DL["DatasetLoaderInfra"]
  DL --> DS["List VlmCalibSample"]
  QCFG --> IC["InferenceConfig"]
  QS --> AD["SD ModelAdapter"]
  AD --> PIPE["Wan / Hunyuan Pipeline"]
  QS --> RUN["LayerWiseRunner"]
  DS --> AD
  IC --> AD
  PIPE --> DUMP["dump calib data"]
  DUMP --> RUN
```

---

## 3. 功能点分解

| 序号 | 功能点分解 | 功能点描述 |
|------|------------|------------|
| 1 | SD 校准数据加载生效 | `multimodal_sd_modelslim_v1` 从 YAML `dataset` 读取校准数据，经 dataset loader 转为 `VlmCalibSample`，再传入校准推理（重构路径为 `inference_dump_calib_data`）。**已实现（重构路径）**。 |
| 2 | 推理参数配置收敛 | 将宽泛 `model_config` 收敛为 `inference_config`；迁移期兼容 `model_config` 且互斥。**已实现**。 |
| 3 | 模型适配器参数 schema | 各场景适配器声明 `InferenceConfig`，由 `validate_inference_config` 前置校验。**已实现**。 |
| 4 | 校准推理入参化 | 不再隐式依赖 `args.prompt` / `args.image`；显式接收 dataset 与 `inference_config`。**已实现**（`inference_dump_calib_data`）。 |
| 5 | 运行态配置收敛 | 以 `configure_runtime` 替代宽泛 `set_model_args`；Legacy 仍保留 `set_model_args`。**已实现（重构）/ 兼容保留（Legacy）**。 |
| 6 | 量化上下文收敛 | 以 `quantization_context` 包装 Runner；不塞入 `generate_model_forward`。**已实现（重构）**。 |
| 7 | pipeline 生命周期收敛 | pipeline 加载合入 `init_model`；删除重构路径上的薄包装 `load_pipeline`。**已实现（重构）**。 |
| 8 | Wan2.2 按场景拆分（对外） | T2V/I2V/TI2V 独立 `model_type` 与 `t2v/`、`i2v/`、`ti2v/` 子目录。**已实现**。 |
| 9 | 内部 expert 子适配器 | low/high 子适配器供 LayerWiseRunner 调度，不注册 `model_type`。**已实现**。 |
| 10 | 按 expert 覆盖量化配置 | `expert_process` 为各 expert 配置独立 `process`。**待实现**；当前共用 `spec.process`。 |
| 11 | `get_expert_adapter` | 量化服务按 expert 取子适配器；T2V/I2V 未绑定报错，TI2V `''` 可回退 `self`。**已实现**。 |
| 12 | 异常配置前置校验 | dataset、inference_config、样本字段、专家名与 `init_model` 键一致性等。**已实现（持续加强）**。 |

---

## 4. 实现设计

### 4.1 功能实现思路

#### 4.1.1 双分支量化服务（新增设计）

量化服务按适配器实现的接口类型分发，**不破坏主仓并行开发**：

- **`MultimodalPipelineInterface`** → `_quant_process`：Wan2.2 三场景、HunyuanVideo。
- **`LegacyMultimodalPipelineInterface`** → `_quant_process_legacy`：`wan2_1`、`flux1`、`qwen_image_edit`、旧 `wan2_2`（`Wan2Point2Adapter`）等。

重构路径不再在 `quant_service` 内硬编码 `.pth` dump 路径与 `input()` 交互（Legacy 仍保留旧行为）。

#### 4.1.2 SD 校准数据加载

`quant_process` 在 dump 前：

1. 从 `quant_config.spec.dataset` 读取数据集名。
2. `dataset_loader.get_dataset_by_name(dataset_name)`。
3. `model_adapter.handle_dataset(raw)` → 各场景 `validate_calib_samples`。
4. `prepare_calib_data(..., dataset, inference_config)` 内触发 `inference_dump_calib_data`。

统一使用 `VlmCalibSample`；场景由 `model_type` 固定，**不用 YAML `task` 切换 pipeline**。

| 场景 | 样本规则 |
|------|----------|
| T2V | `text` 非空；禁止 `image` |
| I2V | `text`、`image` 均必填 |
| TI2V | `text` 非空；`image` 可选（无图/有图对应推理仓 t2v/i2v 分支） |

#### 4.1.3 `model_config` 到 `inference_config`

- 优先 `multimodal_sd_config.inference_config`。
- 兼容 `model_config`（warning，deprecated）。
- 二者**互斥**，同时存在则 `SchemaValidateError`。
- 校验入口：**`validate_inference_config(model_adapter, sd_config)`**（`quant_config.py`），调用 `get_inference_config_class().model_validate(raw)`；**不在适配器暴露** `build_inference_config()`。

Wan2.2 T2V 示例字段：`size`、`frame_num`、`sample_shift`、`sample_solver`、`sample_steps`、`sample_guide_scale`（仅 **float**，与 `generate.py` CLI 一致）、`base_seed`、`offload_model` 等；`task` 若填写须与 `scene_task` 一致。

#### 4.1.4 `configure_runtime` 与 `set_model_args`

| 维度 | 配置校验（服务层 + schema） | 运行态（`configure_runtime`） |
|------|---------------------------|--------------------------------|
| 阶段 | 进入重操作前 | `init_model` 之前 |
| 输入 | YAML 推理 dict | 已校验 `InferenceConfig` |
| 职责 | 类型、白名单、场景字段 | argv 桥接 → `model_args`；pipeline 在 `init_model` 加载 |

**推荐调用顺序（重构路径）**：

```
validate_inference_config → configure_runtime → init_model
  → handle_dataset → prepare_calib_data → quantize_multi_expert_models
```

Legacy 仍为：`set_model_args` → `load_pipeline` → `init_model` → `run_calib_inference`。

#### 4.1.5 校准推理与 dump

重构路径用 **`inference_dump_calib_data(dataset, inference_config)`** 替代原 `run_calib_inference()` 隐式读 `model_args`；各场景子类实现 `_generate_video`，通过 `_runtime_value(inference_config, name)` 取值（优先 config，回退 `model_args`）。

**`prepare_calib_data`** 由适配器封装 `load_cached_data_for_models` 与 pth 路径规则，量化服务只消费返回的 `calib_data` 字典。

#### 4.1.6 `quantization_context` 与 `apply_quantization`

- `generate_model_forward` 仅描述 block 级 forward，不承载 autocast/no_sync。
- 重构路径：`LayerWiseRunner` + `expert_adapter.quantization_context()`。
- Legacy：`apply_quantization(partial(runner.run, ...))` 保留。

#### 4.1.7 Wan2.2 场景拆分与 expert 子适配器

**两层拆分：**

| 层级 | 对外 | 职责 |
|------|------|------|
| 场景 adapter | 是（`Wan2.2-T2V-A14B` 等） | pipeline、dataset、inference_config、dump、`get_expert_adapter` |
| expert 子适配器 | 否 | 单 expert 的 forward/visit、`quantization_context` |

`init_model()` 返回键名：

- T2V/I2V：`low_noise_model`、`high_noise_model`。
- TI2V：`""` → 单 `transformer`。

**`get_expert_adapter`（已实现）**：

- T2V/I2V：未绑定 → `InvalidModelError`（禁止回退父 adapter，避免错误 `quantization_context`）。
- TI2V：仅 `expert_name == ""` 且未绑定时可回退 `self`。

**Wan2.2 `sample_guide_scale` 与推理 CLI 对齐**：YAML 仅允许标量 float；省略则由 `generate._validate_args` 从 `WAN_CONFIGS` 回填双专家默认 tuple；禁止在 YAML 写二元组（与 `generate.py --sample_guide_scale type=float` 一致）。

#### 4.1.8 按 expert 覆盖量化配置（`expert_process`，待实现）

规划在 `MultimodalSDConfig` 增加 `expert_process`；`resolve_process_for_expert(quant_config, expert_name)`：

- 未配置 expert → `spec.process`。
- 已配置 expert → **完全替换**该 expert 的 process（避免 merge 歧义）。
- key 须为 `init_model()` 返回 key 的子集。

**当前实现**：`final_process_cfg = copy.copy(quant_config.spec.process)`，所有 expert 相同。

#### 4.1.9 对现有功能的影响

- **无破坏性变更**：Legacy `model_type` 与接口保持不变。
- **新 `model_type`**（Wan2.2 三场景、HunyuanVideo）须使用新 YAML 字段（`dataset`、`inference_config`）。
- 旧单体 `wan2_2` 入口仍可用，但不承载新特性开发。

---

### 4.2 功能实现设计

#### 4.2.1 组件图

```mermaid
classDiagram
  class MultimodalSDQuantService {
    +quant_process()
    -_quant_process()
    -_quant_process_legacy()
    -_quantize_multi_expert_models()
  }
  class DatasetLoaderInfra {
    +get_dataset_by_name()
  }
  class MultimodalPipelineInterface {
    +get_inference_config_class()
    +configure_runtime()
    +prepare_calib_data()
    +inference_dump_calib_data()
    +quantization_context()
    +get_expert_adapter()
  }
  class LegacyMultimodalPipelineInterface {
    +set_model_args()
    +load_pipeline()
    +run_calib_inference()
    +apply_quantization()
  }
  class Wan2_2BaseModelAdapter
  class Wan2_2T2VModelAdapter
  class Wan2_2ExpertSubAdapter
  DatasetLoaderInfra <-- MultimodalSDQuantService
  MultimodalPipelineInterface <|.. Wan2_2BaseModelAdapter
  Wan2_2BaseModelAdapter <|-- Wan2_2T2VModelAdapter
  Wan2_2BaseModelAdapter o-- Wan2_2ExpertSubAdapter
  MultimodalSDQuantService --> MultimodalPipelineInterface
  MultimodalSDQuantService --> LegacyMultimodalPipelineInterface
```

组件图说明：用户只选场景 `model_type`；`MultimodalSDQuantService` 根据适配器类型选择新旧编排；重构路径下每个 expert 的 `LayerWiseRunner` 使用 `get_expert_adapter` 返回的子适配器（Legacy 仍切换 `transformer` 并用场景 adapter 驱动 Runner）。

#### 4.2.2 配置解析流程图

```mermaid
flowchart TD
  A["读取 YAML spec"] --> B["解析 multimodal_sd_config"]
  B --> C{"存在 inference_config?"}
  C -->|是| D["raw = inference_config"]
  C -->|否| E{"存在 model_config?"}
  E -->|是| F["raw = model_config + warning"]
  E -->|否| G["raw = 空字典，走 schema 默认"]
  D --> H{"inference_config 与 model_config 并存?"}
  F --> H
  H -->|是| I["SchemaValidateError"]
  H -->|否| J["validate_inference_config(adapter, sd_config)"]
  J --> K{"Pydantic 校验通过?"}
  K -->|否| L["SchemaValidateError"]
  K -->|是| M["configure_runtime(inference_config)"]
```

该流程保证推理参数在进入 `generate.py` / `hyvideo` 解析前完成校验；未知字段、类型错误、T2V/I2V 下 `sample_guide_scale` 二元组等在此阶段失败。

#### 4.2.3 校准数据流程图

```mermaid
flowchart TD
  A["spec.dataset"] --> B{"dataset 为空?"}
  B -->|是| C["dump 开启时由适配器/服务策略处理"]
  B -->|否| D["dataset_loader.get_dataset_by_name"]
  D --> E["原始样本列表"]
  E --> F["handle_dataset"]
  F --> G["validate_calib_samples 按场景"]
  G -->|失败| H["SchemaValidateError"]
  G -->|成功| I["List VlmCalibSample"]
  I --> J["prepare_calib_data"]
  J --> K["inference_dump_calib_data"]
  K --> L["per-expert calib pth"]
```

重构路径不再以 `model_args.prompt` / `model_args.image` 作为校准数据唯一来源。

#### 4.2.4 dump 与量化时序图

```mermaid
sequenceDiagram
  participant QS as MultimodalSDQuantService
  participant DL as DatasetLoader
  participant Scene as SceneAdapter
  participant Sub as ExpertSubAdapter
  participant PIPE as SD Pipeline
  participant RUN as LayerWiseRunner

  QS->>Scene: validate_inference_config
  QS->>Scene: configure_runtime
  QS->>Scene: init_model
  Scene-->>QS: models dict
  QS->>DL: get_dataset_by_name
  QS->>Scene: handle_dataset
  QS->>Scene: prepare_calib_data
  Scene->>Scene: inference_dump_calib_data
  Scene->>PIPE: generate
  PIPE-->>QS: calib pth per expert

  loop 每个 expert_name
    QS->>Scene: get_expert_adapter(expert_name)
    Scene-->>Sub: ExpertSubAdapter
    Note over QS: expert_process 待实现，当前共用 spec.process
    QS->>RUN: LayerWiseRunner(adapter=Sub)
    QS->>Sub: quantization_context()
    RUN->>RUN: run(model, calib_data)
  end
```

时序强调：场景 adapter 负责 dump；Runner 使用子适配器与 per-expert `quantization_context`；不再依赖 `model_adapter.transformer = expert_model`（重构路径）。

#### 4.2.5 Wan2.2 场景与 expert 类图

```mermaid
classDiagram
  class Wan2_2BaseModelAdapter {
    +scene_task
    +configure_runtime()
    +get_expert_adapter()
    +_bind_expert_sub_adapters()
    +_namespace_to_argv()
  }
  class Wan2_2T2VModelAdapter
  class Wan2_2I2VModelAdapter
  class Wan2_2TI2VModelAdapter
  class Wan2_2ExpertSubAdapter {
    <<internal>>
    +expert_name
    +quantization_context()
  }
  class Wan2_2LowNoiseSubAdapter
  class Wan2_2HighNoiseSubAdapter
  Wan2_2BaseModelAdapter <|-- Wan2_2T2VModelAdapter
  Wan2_2BaseModelAdapter <|-- Wan2_2I2VModelAdapter
  Wan2_2BaseModelAdapter <|-- Wan2_2TI2VModelAdapter
  Wan2_2ExpertSubAdapter <|-- Wan2_2LowNoiseSubAdapter
  Wan2_2ExpertSubAdapter <|-- Wan2_2HighNoiseSubAdapter
  Wan2_2T2VModelAdapter o-- Wan2_2LowNoiseSubAdapter
  Wan2_2T2VModelAdapter o-- Wan2_2HighNoiseSubAdapter
```

类图说明：场景维度无 `task` 分支；expert 维度通过子适配器绑定模块；子适配器不注册插件，仅服务 LayerWiseRunner。

---

### 4.4 接口描述

| 接口名称 | 接口描述 | 接口类型 | 所属系统元素 | 输入要求/参数 | 输出要求/参数 | SLA定义 | 约束和注意事项 |
|----------|----------|----------|--------------|---------------|---------------|---------|----------------|
| `validate_inference_config` | 将 YAML 推理 dict 转为场景 `InferenceConfig` 并校验 | 对内 | msModelSlim | `MultimodalPipelineInterface`、`MultimodalSDConfig` | 校验后的 `BaseModel` | 秒级 | `inference_config` 与 `model_config` 互斥；失败抛 `SchemaValidateError` |
| `get_inference_config_class` | 返回场景嵌套 InferenceConfig 类 | 对内 | msModelSlim | 无 | `Type[BaseModel]` | O(1) | 各场景 adapter 实现 |
| `configure_runtime` | 将 InferenceConfig 落到 `model_args` 等运行态 | 对内 | msModelSlim | 已校验 `InferenceConfig` | 无 | 不引入推理耗时 | 不执行 generate；Wan2.2 经 `_namespace_to_argv` 对齐 generate CLI |
| `handle_dataset` | 校验并规范校准样本 | 对内 | msModelSlim | loader 输出 / `VlmCalibSample` 列表 | `List[VlmCalibSample]` | 与样本数线性 | 等价原设计 `normalize_calib_dataset` |
| `prepare_calib_data` | 适配器自定义 dump/cache | 对内 | msModelSlim | models、dump_config、save_path、dataset、inference_config | `{expert_name: calib}` | 受推理耗时影响 | 服务层不绑 pth 细节 |
| `inference_dump_calib_data` | 浮点推理写校准数据 | 对内 | msModelSlim | dataset、inference_config | 无（落盘由 hook） | 受 generate 耗时影响 | 替代重构路径 `run_calib_inference` |
| `quantization_context` | autocast、no_grad、no_sync 等 | 对内 | msModelSlim | 无（读 adapter 已绑定模块） | context manager | 不改变 Runner 调度 | 子适配器包装单 expert DiT |
| `get_expert_adapter` | 返回 Runner 用子适配器 | 对内 | msModelSlim | 与 `init_model()` key 一致 | `PipelineInterface` | O(1) | T2V/I2V 未绑定抛 `InvalidModelError`；TI2V `''` 可回退 self |
| `resolve_process_for_expert` | 解析 per-expert process（规划） | 对内 | msModelSlim | quant_config、expert_name | process 列表 | 线性 | **待实现**；`expert_process` 未知 key 报错 |
| `set_model_args` / `load_pipeline` / `run_calib_inference` / `apply_quantization` | Legacy 主仓接口 | 对内 | msModelSlim | 旧 model_config 等 | 依 Legacy 语义 | 依模型 | 仅 Legacy 适配器；重构路径不使用 |

---

### 4.6 代码设计

#### 4.6.1 `core/quant_service/multimodal_sd_v1/`

- **`quant_config.py`**：`MultimodalSDConfig.resolve_inference_raw()`、`validate_inference_config()`；`MultiExpertQuantConfig`。
- **`pipeline_interface.py`**：`MultimodalPipelineInterface` 抽象方法及推荐调用顺序注释。
- **`legacy_pipeline_interface.py`**：主仓兼容接口，与重构接口并存。
- **`quant_service.py`**：
  - `quant_process` → `_quant_process` / `_quant_process_legacy` 分发；
  - `_quantize_multi_expert_models`：`get_expert_adapter` + `quantization_context`；
  - `_quantize_multi_expert_models_legacy`：`transformer` 切换 + `apply_quantization`。

#### 4.6.2 `model/wan2_2/`

- **`base_model_adapter.py`**：`Wan2_2BaseModelAdapter`（分区：流水线、运行时、子适配器装配、argv 桥接、pipeline 加载）。
- **`expert_sub_adapter.py`**：`Wan2_2ExpertSubAdapter`、`Wan2_2LowNoiseSubAdapter`、`Wan2_2HighNoiseSubAdapter`。
- **`constants.py`**：`TASK_TYPES`、`DUAL_EXPERT_SCENE_TASKS`、`DEFAULT_SIZE`、`EXAMPLE_PROMPT`。
- **`t2v/`、`i2v/`、`ti2v/`**：各场景 `model_adapter.py` + 独立 `loader.py`；`config.ini` 注册 `wan2_2_t2v` 等。
- **`model_adapter.py` + `loader.py`**：Legacy `Wan2Point2Adapter`，入口 `wan2_2`。

#### 4.6.3 `model/hunyuan_video/`

- **`model_adapter.py`**：`HunyuanVideoModelAdapter` 实现 `MultimodalPipelineInterface`。
- **`constants.py`**：`HYVIDEO_CLI_LIST_FIELDS`（`video_size` → `--video-size H W`）。

#### 4.6.4 配置入口 `config/config.ini`

```
wan2_2      → Wan2_2AdapterLoader（Legacy）
wan2_2_t2v  → Wan2_2T2VAdapterLoader
wan2_2_i2v  → Wan2_2I2VAdapterLoader
wan2_2_ti2v → Wan2_2TI2VAdapterLoader
hunyuan_video → HunyuanVideoAdapterLoader
```

#### 4.6.5 推荐 YAML 形态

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
    inference_config:
      size: "1280*720"
      frame_num: 81
      sample_steps: 40
      sample_guide_scale: 3.5
      base_seed: 42
```

```jsonl
{"text": "A cat on the beach.", "image": "examples/i2v_input.JPG"}
```

#### 4.6.6 待实现代码（功能点 10）

- `MultimodalSDConfig.expert_process`、`ExpertQuantOverride`。
- `resolve_process_for_expert()`，在 `_quantize_multi_expert_models` 中替换 `copy.copy(spec.process)`。

---

## 5. DFx设计

### 5.2 安全设计

| 安全风险类型 | 对应的具体校验内容和看护 |
|--------------|--------------------------|
| 文件路径非法 | dataset、`image` 路径须符合安全读路径策略；禁止路径穿越 |
| 配置字段注入 | `InferenceConfig` 使用 `extra="forbid"`；未知字段 `SchemaValidateError` |
| 类型错误 | `frame_num`、`sample_steps` 等为整数；`sample_guide_scale` 为数值 |
| 资源风险 | 限制 `frame_num`、分辨率、采样步数合理范围（随场景 schema 加强） |
| 场景与样本不匹配 | I2V 缺 `image`、T2V 带 `image` 等由 `validate_calib_samples` 拒绝 |
| 场景与 model_type 冲突 | `inference_config.task` 若存在须与 `scene_task` 一致，否则 schema 报错 |
| dump 路径风险 | `dump_data_dir` 为空用 `save_path`；非空须可写且合法 |
| expert 配置错配 | T2V/I2V `get_expert_adapter` 未绑定即 `InvalidModelError`；规划中对 `expert_process` 未知 key 报错 |
| CLI 语义一致 | Wan2.2 `sample_guide_scale` 仅 float，禁止 YAML 二元组，与 `generate.py` 一致 |
| 外部依赖错误 | 导入 `wan` / `hyvideo` / `mindiesd` 失败时给出安装与 `PYTHONPATH` 提示 |

### 5.3 兼容性设计

- **`model_config` 迁移期可读**，`resolve_inference_raw` 输出 warning；与 `inference_config` **互斥**。
- **Legacy 接口保留**：`set_model_args`、`load_pipeline`、`run_calib_inference`、`apply_quantization` 供主仓模型使用。
- **旧 `wan2_2` `model_type`** 仍指向 `Wan2Point2Adapter`；新能力通过 `Wan2.2-T2V-A14B` 等场景 `model_type` 使用。
- **双分支共存**：主仓开发者无需立即迁移；重构模型走 `MultimodalPipelineInterface`。
- **`dataset` 缺失**：迁移期 Legacy 仍可从 `model_config.prompt/image` 驱动；新配置应显式配置 `dataset`（重构路径依赖 `spec.dataset`）。

---

## 6. 测试设计

### 6.1 单元测试

| 测试用例 | 覆盖功能点 | 预期结果 | 代码位置（已实现） |
|----------|------------|----------|-------------------|
| `test_sd_config_prefers_inference_config` | 2 | 优先读 `inference_config` | quant_config 相关用例（若有） |
| `test_validate_inference_config_returns_t2v_config_when_valid` | 2、3 | 合法字段解析成功 | `test_inference_config.py` |
| `test_validate_inference_config_raises_schema_error_when_task_mismatched` | 12 | task 与场景不一致失败 | `test_inference_config.py` |
| `test_validate_inference_config_raises_schema_error_when_guide_scale_is_tuple` | 12 | 二元组 guide_scale 拒绝 | `test_inference_config.py` |
| `test_dataset_loader_called_by_sd_service` | 1 | 调用 `get_dataset_by_name` | `test_multimodal_sd_quant_service.py` |
| `test_prepare_calib_data_delegates_to_adapter` | 1、4 | 服务层调用适配器 prepare | `test_multimodal_sd_quant_service.py` |
| `test_runner_uses_expert_sub_adapter` | 9、11 | Runner adapter 为子适配器 | `test_multimodal_sd_quant_service.py` |
| `test_skips_tuple_sample_guide_scale_to_match_generate_cli` | 2、12 | argv 不传 tuple | `test_base_model_adapter_argv.py` |
| `test_serializes_scalar_sample_guide_scale_when_float` | 2 | 标量进 CLI | `test_base_model_adapter_argv.py` |
| `test_raises_invalid_model_error_when_low_noise_sub_adapter_missing` | 11 | 双专家未绑定失败 | `test_get_expert_adapter.py` |
| `test_falls_back_to_self_when_ti2v_empty_expert_not_bound` | 11 | TI2V `''` 回退 | `test_get_expert_adapter.py` |
| `test_expands_video_size` | 3 | Hunyuan `--video-size H W` | `test_namespace_to_argv.py` |
| `test_low_noise_sub_adapter_implements_quarot_and_fa3` | 9 | 子适配器接口 | `test_expert_sub_adapter.py` |
| `test_resolve_process_per_expert` | 10 | per-expert process | **待补充** |
| `test_expert_process_unknown_key_raises` | 10、12 | 未知 expert key | **待补充** |

### 6.2 接口测试

| 接口 | 测试内容 | 预期结果 |
|------|----------|----------|
| `validate_inference_config` | 合法/非法字段、边界值、互斥 `model_config` | 合法返回对象；非法 `SchemaValidateError` |
| `configure_runtime` | mock `generate._parse_args`，检查 argv | `model_args` 与 CLI 一致；tuple 不进 argv |
| `handle_dataset` / `validate_calib_samples` | T2V/I2V/TI2V 样本 | 按场景通过或报错 |
| `inference_dump_calib_data` | mock generate | 使用 dataset `text`/`image` 与 inference_config |
| `get_expert_adapter` | T2V/I2V/TI2V 绑定与未绑定 | 见 §6.1 |
| `quantization_context` | 进入/退出顺序 | 异常可透传；双专家 no_sync 覆盖 low/high |

### 6.3 业务场景测试

| 用例描述 | 预置条件 | 操作步骤 | 预期结果 |
|----------|----------|----------|----------|
| Wan2.2 T2V 使用 dataset 校准 | `model_type=Wan2.2-T2V-A14B`，配置 `dataset` 与 `inference_config` | 执行量化 | dump 使用 dataset `text`，完成量化 |
| Wan2.2 I2V 使用 dataset 校准 | `model_type=Wan2.2-I2V-A14B`，dataset 含 `text`+`image` | 执行量化 | 每条样本带图完成 dump 与量化 |
| Wan2.2 TI2V 无图/有图 | `model_type=Wan2.2-TI2V-5B`，样本可选 `image` | 执行量化 | 与推理仓分支一致 |
| HunyuanVideo 重构路径 | `model_type=HunyuanVideo`，`inference_config`+`dataset` | 执行量化 | 走 `_quant_process` 完成 |
| Legacy wan2_2 兼容 | `model_type=wan2_2`，旧 `model_config` | 执行量化 | 走 `_quant_process_legacy`，行为与主仓一致 |
| Wan2.2 I2V low/high 不同量化（规划） | 配置 `expert_process` | 执行量化 | 两路 process 与配置一致；**待 expert_process 实现后执行** |

### 6.4 异常场景测试

| 异常场景 | 输入示例 | 预期错误 |
|----------|----------|----------|
| dataset 不存在 | `dataset: missing.jsonl` | 路径不存在，提示检查 dataset |
| I2V 缺 image | `{"text": "..."}` | `SchemaValidateError` |
| T2V 带 image | 样本含 `image` | `SchemaValidateError` |
| `text` 为空 | `{"text": ""}` | 样本校验失败 |
| inference_config 与 model_config 并存 | 两者同时配置 | `SchemaValidateError` 互斥 |
| `task` 与 model_type 不一致 | T2V adapter + `task: i2v-A14B` | schema 失败 |
| 未知推理字段 | `use_attentioncache: true`（forbid） | `SchemaValidateError` |
| `sample_guide_scale` 二元组 | `[3.0, 4.0]` | schema 拒绝（Wan2.2 T2V/I2V） |
| 双专家 get_expert_adapter 未绑定 | 未调用 `_bind_expert_sub_adapters` | `InvalidModelError` |
| TI2V 错误 expert 名 | `get_expert_adapter("low_noise_model")` | `InvalidModelError` |
| 推理依赖缺失 | 未安装 `wan` | `ImportError` 含 PYTHONPATH 提示 |
| expert_process 键错误（规划） | TI2V 配置 `low_noise_model` | 校验失败 |
| dump 关闭且需校准数据 | `enable_dump: false` + 静态量化 | Legacy 可能 `input()`；重构路径由适配器策略处理 |

---

*文档版本：与 `codes/sd_refactor/msmodelslim` 重构实现同步；功能点 10（`expert_process`）为下一迭代。*
