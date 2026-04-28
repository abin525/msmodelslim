# 量化配置校验规则补全 — 开发方案设计与修改说明

> commit: `8dfc170` — `[feature] add standalone config validation script and clean up framework integration`
> 需求文档: `新增需求.md`（SR + AR）

---

## 1. 需求设计方案总览

本次需求分为两个独立但互补的部分：

```
┌─────────────────────────────────────────────────────────────────┐
│                    量化配置校验规则补全                           │
├────────────────────────────┬────────────────────────────────────┤
│  Part A                    │  Part B                            │
│  独立配置校验脚本           │  配置参数补全校验                   │
│  config_check.py           │  框架内校验规则增强                  │
├────────────────────────────┼────────────────────────────────────┤
│  目标: 用户无需安装          │  目标: 量化执行时自动校验            │
│  msmodelslim 即可校验配置    │  所有配置字段的基本类型约束          │
├────────────────────────────┼────────────────────────────────────┤
│  交付物:                    │  交付物:                            │
│  • config_check.py          │  • utils/validation/ 新增校验函数   │
│  • docs/usage.md 更新       │  • 28 个配置类补全校验注解           │
│                            │  • test_value.py 补全测试           │
└────────────────────────────┴────────────────────────────────────┘
```

### Part A：独立配置校验脚本 `config_check.py`

**设计目标**：提供一个零依赖（无需安装 msmodelslim）的命令行工具，Agent可利用该脚本校验量化 YAML 配置文件的格式合法性。

**设计要点**：
- 自包含：内联所有 Pydantic 模型定义（V0QuantConfig、V1QuantConfig 等），不 import msmodelslim
- 只读安全：仅 `open(path, 'r')` + `yaml.safe_load()`，不写入文件、不执行代码
- 精确报错：Pydantic `ValidationError` 提供字段级定位（loc 路径），配合 `_FIELD_SUGGESTIONS` 映射给出修复建议
- 支持 4 种 apiversion：`modelslim_v0`、`modelslim_v1`、`multimodal_vlm_modelslim_v1`、`multimodal_sd_modelslim_v1`

**使用方式**：
```bash
python config_check.py <config_yaml_path> [<config_yaml_path2> ...]
```

**输出示例**：
```
[config.yaml] FAILED, 2 error(s)
type   loc              msg                                        suggestion
error  spec.dataset     String should have at most 4096 characters  Path to calibration dataset file (string, max 4096 characters).
error  spec.process.1   Extra inputs are not permitted              ...
```

### Part B：配置参数补全校验

**设计目标**：在 msModelSlim 框架内部，对所有量化配置的 Pydantic BaseModel 字段补全基本类型校验约束，使得配置在进入量化流程前即被拦截，而非在运行时产生未定义错误。

**设计要点**：
- 复用已有模式：基于 Pydantic `AfterValidator` + `Annotated` 类型注解，与现有校验风格一致
- 统一校验函数库：在 `utils/validation/value.py` 中新增通用校验函数，在 `pydantic.py` 中提供对应包装器
- 三种修改模式：
  - 模式 A：字符串字段加长度校验（≤ 200 字符）
  - 模式 B：数值字段改用自定义范围校验器（错误信息含字段名）
  - 模式 C：配置类禁止额外字段（`extra='forbid'`）
- 覆盖范围：Practice、QuantService、Format、AnalysisService、TuneStrategy、18 个 Processor、Session

---

## 2. 模块修改总览

![png](./plantuml-diagram.png)

上图展示了 Part B 中各模块的修改关系。`config_check.py`（Part A）为独立脚本，不在此图中体现。

---

## 3. YAML 示例 — 哪些字段需要校验

以下为一个覆盖全部校验字段的 `modelslim_v1` 完整 YAML 示例。每个需要校验的字段均以 `# ← 校验` 标注：

```yaml
# ============================================================
# apiversion: 决定使用哪套配置 Schema
# 可选值: modelslim_v0 | modelslim_v1 | multimodal_vlm_modelslim_v1 | multimodal_sd_modelslim_v1
# ============================================================
apiversion: "modelslim_v1"

# ============================================================
# metadata: 量化配置元数据（可选）
# ============================================================
metadata:
  # ← 校验: 字符串长度 ≤ 200（默认 max_len）
  config_id: "Qwen3-30B-W8A8"

  # ← 校验: 数值范围 ≥ 0（in_range(min_val=0)）
  score: 95.0

  label:
    # ← 校验: 大于 0（greater_than_zero，支持 int/float/Decimal）
    w_bit: 8
    # ← 校验: 大于 0
    a_bit: 8
    # ← 校验: 布尔类型（Pydantic 原生校验，无需额外 validator）
    is_sparse: false
    # ← 校验: 布尔类型
    kv_cache: false

  # ← 校验: 列表中每个字符串长度 ≤ 200
  verified_model_types:
    - "Qwen3-30B"
    - "Qwen3-30B-A3B"

  # ← 校验: 字典类型，允许空字典（allow_empty_dict）
  verified_tags:
    Qwen3-30B:
      - ["MindIE", "Atlas_A2_Inference"]
      - ["vLLM-Ascend", "Atlas_A3_Inference"]

# ============================================================
# spec: 量化服务配置
# ============================================================
spec:
  # ← 校验: 枚举值（auto | model_wise | layer_wise | dp_layer_wise）
  runner: "auto"

  # ← 校验: 字符串长度 ≤ 4096（validate_str_length(max_len=4096)）
  dataset: "mix_calib.jsonl"

  # ← 校验: 列表类型，允许空列表（allow_empty_list）
  #         每个元素必须是 dict 且包含 'type' 字段
  #         extra='forbid'：不允许未定义的额外字段
  prior:
    - process:
        - type: "adapt_rotation"
          steps: 20              # ← 校验: in_range(1, 1000)
          layer_type:
            - "up_proj"          # ← 校验: 字符串长度 ≤ 200
          max_samples: 2048      # ← 校验: in_range(1, 100000)
      dataset: "calib_stage1.jsonl"  # ← 校验: 字符串长度 ≤ 4096

  # ← 校验: 列表类型，每个元素必须是 dict 且包含 'type' 字段
  process:
    - type: "smooth_quant"
      alpha: 0.5                 # ← 校验: validate_normalized_value → (0, 1)
      symmetric: true
      include:                   # ← 校验: 列表中每个字符串长度 ≤ 200
        - "*"
      exclude: []                # ← 校验: 同上，允许空列表

    - type: "linear_quant"
      qconfig:
        w_bit: 8
        a_bit: 8
        w_sym: true
        act_sym: false
      include:
        - "*self_attn*"
        - "*mlp*"
      exclude:
        - "*lm_head*"

    - type: "awq"
      n_grid: 20                 # ← 校验: greater_than_zero（int/float/Decimal）
      enable_subgraph_type:
        - "norm-linear"
        - "linear-linear"
      include: ["*"]
      exclude: []

    - type: "float_sparse"
      sparse_ratio: 0.3          # ← 校验: in_range(0.0, 1.0)
      include: ["*"]
      exclude: []

    - type: "flatquant"
      include: ["*"]
      exclude: []

    - type: "autoround_quant"
      iters: 10                  # ← 校验: greater_than_zero
      strategies:
        - qconfig:
            w_bit: 4
            a_bit: 8
          include: ["*"]
          exclude: []

    - type: "fa3_quant"
      include: ["*"]
      exclude: []

    - type: "online_quarot"
      include: ["*"]
      exclude: []
      block_size: -1

    - type: "kv_smooth"
      smooth_factor: 1.0         # ← 校验: greater_than_zero
      include: ["*"]
      exclude: []

    - type: "iter_smooth"
      alpha: 0.9
      scale_min: 0.00001
      symmetric: true
      include: ["*"]
      exclude: []

    - type: "unary_analysis"
      method: "kurtosis"
      patterns:                  # ← 校验: 列表中每个字符串长度 ≤ 200
        - "*"

    - type: "binary_analysis"
      method: "mse"
      patterns:
        - "*"

  # ← 校验: 列表类型，每个元素必须是 dict 且包含 'type' 字段
  save:
    - type: "ascendv1_saver"
      part_file_size: 4          # ← 校验: in_range(min_val=0)
      ext: {}

    - type: "mindie_format_saver"
      part_file_size: 4          # ← 校验: in_range(min_val=0)
      ext: {}
```

---

## 4. 修改模式总结

Part B 中所有模块变更遵循以下三种统一模式：

### 模式 A：字符串字段加长度校验

```python
# 修改前
field_name: str = "default"
field_name: List[str] = Field(default_factory=list)

# 修改后
field_name: Annotated[str, AfterValidator(validate_str_length())] = "default"
field_name: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(default_factory=list)
```

**适用场景**：所有用户可自由输入的字符串字段（config_id、patterns、include、exclude、dataset 等）

### 模式 B：数值字段改用自定义范围校验器

```python
# 修改前（Pydantic 原生约束，错误信息不含字段名）
field_name: int = Field(gt=0)
field_name: float = Field(ge=0.0, le=1.0)

# 修改后（自定义 AfterValidator，错误信息含字段名）
field_name: Annotated[int, AfterValidator(greater_than_zero)]
field_name: Annotated[float, AfterValidator(in_range(min_val=0.0, max_val=1.0))]
```

**适用场景**：所有数值参数字段（score、part_file_size、steps、max_samples、n_grid、sparse_ratio 等）

### 模式 C：配置类禁止额外字段

```python
# 修改前（默认 extra='ignore'，拼写错误静默通过）
class MyConfig(BaseModel):
    field_name: str = "value"

# 修改后（extra='forbid'，拼写错误立即报错）
class MyConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    field_name: str = "value"
```

**适用场景**：结构固定的配置类（PriorStageConfig、ModelslimV1ServiceConfig）

---

## 5. Part A 详细修改说明：`config_check.py`

### 5.1 文件概述

| 属性 | 说明 |
|------|------|
| 路径 | 项目根目录 `config_check.py` |
| 行数 | 611 行 |
| 依赖 | Python 标准库 + `pydantic` + `PyYAML`（不依赖 msmodelslim） |
| 入口 | `main()` → `argparse` 解析 → `check_quant_config()` → `display_result()` |

### 5.2 核心组件

| 组件 | 行范围 | 说明 |
|------|--------|------|
| 校验辅助函数 | L96-155 | `_validate_str_length`、`_greater_than_zero`、`_in_range`、`_non_empty_string` 及其 Pydantic 包装器，从 `msmodelslim/utils/validation/value.py` 内联 |
| Pydantic 数据模型 | L162-298 | `LabelConfig`、`Metadata`、`PriorStageConfig`、`V1ServiceConfig`、`VLMServiceConfig`、`SDServiceConfig`、`V0QuantSpec` 等，从 `msmodelslim/core/` 内联 |
| 配置注册表 | L293-298 | `_QUANT_CONFIG_REGISTRY` 映射 apiversion → Config 类 |
| 字段建议映射 | L302-386 | `_FIELD_SUGGESTIONS` 字典，为每个字段路径提供详细的修复建议文本 |
| 错误提取 | L435-484 | `_collect_errors()` 递归遍历 Pydantic `ValidationError`，提取 loc 路径和建议 |
| 核心校验逻辑 | L492-557 | `check_quant_config()` 函数：加载 YAML → 选择 Config 类 → `model_validate` → 返回 `ConfigCheckResult` |
| 显示 | L565-586 | `display_result()` 格式化输出 PASSED/FAILED + 错误表格 |
| CLI 入口 | L594-630 | `main()` 解析命令行参数，循环校验多个文件 |

### 5.3 与 Part B 的关系

`config_check.py` 内联了 Part B 中所有 Pydantic 模型的**镜像副本**。两者独立运行，但校验逻辑一致。风险点在于未来修改一处需同步修改另一处（见第一版报告风险点 #3）。

---

## 6. Part B 详细修改说明：框架内校验规则增强

### 6.1 通用机制层：`msmodelslim/utils/validation/value.py`

**修改原因**：原有校验函数库缺少以下能力，无法满足 AR 需求中"列表是否支持空列表、字典是否支持空字典、数字是否存在上下界"等要求。

**修改动作**：

| 操作 | 函数 | 说明 |
|------|------|------|
| **新增** | `allow_empty_list(v, param_name)` | 校验值是否为 list 类型，允许 `[]`。解决"列表是否支持空列表"需求 |
| **新增** | `allow_empty_dict(v, param_name)` | 校验值是否为 dict 类型，允许 `{}`。解决"字典是否支持空字典"需求 |
| **新增** | `at_least_one_key(v, param_name)` | 校验 dict 至少有一个键值对。用于不允许空字典的场景 |
| **新增** | `in_range(v, param_name, min_val, max_val)` | 校验数值是否在 `[min_val, max_val]` 范围内。解决"数字是否存在上下界"需求 |
| **移除** | `is_boolean(v, param_name)` | Pydantic 原生支持 `bool` 类型校验，冗余函数移除 |
| **修改** | `greater_than_zero(v, param_name)` | 新增 `Decimal` 类型支持（原仅支持 `int/float`），适配 `AccuracyExpectation.target` 等 Decimal 字段 |
| **修改** | `validate_str_length(input_str, str_name, max_len)` | 默认 `max_len` 从 300 改为 200，对齐 AR 需求"字符串长度不长于 200" |

---

### 6.2 通用机制层：`msmodelslim/utils/validation/pydantic.py`

**修改原因**：value.py 中的通用函数需要对应的 Pydantic `AfterValidator` 包装器，才能在 Pydantic BaseModel 的字段定义中以 `Annotated[T, AfterValidator(fn)]` 方式使用。

**修改动作**：

| 操作 | 函数 | 说明 |
|------|------|------|
| **新增** | `allow_empty_list(v, info)` | 包装 `value.allow_empty_list`，自动获取字段名 |
| **新增** | `allow_empty_dict(v, info)` | 包装 `value.allow_empty_dict` |
| **新增** | `at_least_one_key(v, info)` | 包装 `value.at_least_one_key` |
| **新增** | `in_range(min_val, max_val)` → `validator(v, info)` | 工厂函数，返回闭包，包装 `value.in_range` |
| **移除** | `is_boolean(v, info)` | 随 value.py 一起移除 |
| **修改** | `validate_str_length(max_len)` | 默认值从 300 改为 200 |

---

### 6.3 最佳实践接口：`msmodelslim/core/practice/interface.py`

**修改原因**：`Metadata` 类的 `config_id`、`score`、`verified_model_types` 字段缺乏校验约束。用户可以写入任意长度字符串或负数评分，导致下游排序/筛选异常。

**修改动作**：

| 字段 | 修改前 | 修改后 | 原因 |
|------|--------|--------|------|
| `config_id` | `str = 'Unknown'` | `Annotated[str, AfterValidator(validate_str_length())] = 'Unknown'` | 模式 A：限制配置标识长度 ≤ 200，防止恶意超长字符串 |
| `score` | `float = 100.0` | `Annotated[float, AfterValidator(in_range(min_val=0))] = 100.0` | 模式 B：评分必须 ≥ 0，防止负数评分影响排序 |
| `verified_model_types` | `List[str]` | `List[Annotated[str, AfterValidator(validate_str_length())]]` | 模式 A：列表中每个模型类型字符串长度 ≤ 200 |

---

### 6.4 量化服务配置：`msmodelslim/core/quant_service/modelslim_v1/quant_config.py`

**修改原因**：`ModelslimV1ServiceConfig` 和 `PriorStageConfig` 原先允许额外字段（Pydantic 默认 `extra='ignore'`），导致拼写错误的字段名静默通过校验，用户无法发现配置错误。AR 需求要求"仔细辨别是否允许额外字段"。

**修改动作**：

| 类 | 字段/配置 | 修改前 | 修改后 | 修改模式 |
|----|----------|--------|--------|----------|
| `PriorStageConfig` | `model_config` | 无显式配置（默认 extra='ignore'） | `ConfigDict(extra='forbid')` | 模式 C：禁止额外字段 |
| `PriorStageConfig` | `dataset` | `Optional[str]` | `Optional[Annotated[str, AfterValidator(validate_str_length(max_len=4096))]]` | 模式 A：数据集路径长度 ≤ 4096 |
| `ModelslimV1ServiceConfig` | `model_config` | 无显式配置 | `ConfigDict(extra='forbid')` | 模式 C |
| `ModelslimV1ServiceConfig` | `dataset` | `str = 'mix_calib.jsonl'` | `Annotated[str, AfterValidator(validate_str_length(max_len=4096))] = 'mix_calib.jsonl'` | 模式 A |

---

### 6.5 量化格式配置：`msmodelslim/core/quant_service/modelslim_v1/save/ascendv1.py`

**修改原因**：`AscendV1Config.part_file_size` 无范围校验，用户可设置负数或零值，导致文件分片逻辑异常。

**修改动作**：

| 字段 | 修改前 | 修改后 | 修改模式 |
|------|--------|--------|----------|
| `part_file_size` | `int = 4` | `Annotated[int, AfterValidator(in_range(min_val=0))] = 4` | 模式 B：分片大小必须 ≥ 0 |

---

### 6.6 量化格式配置：`msmodelslim/core/quant_service/modelslim_v1/save/mindie_format.py`

**修改原因**：同 6.5，`MindIEFormatConfig.part_file_size` 缺少范围校验。

**修改动作**：

| 字段 | 修改前 | 修改后 | 修改模式 |
|------|--------|--------|----------|
| `part_file_size` | `int = 4` | `Annotated[int, AfterValidator(in_range(min_val=0))] = 4` | 模式 B |

---

### 6.7 分析服务接口：`msmodelslim/core/analysis_service/interface.py`

**修改原因**：`AnalysisResult.patterns` 是层匹配模式列表，用户可写入超长字符串导致正则匹配性能问题。

**修改动作**：

| 字段 | 修改前 | 修改后 | 修改模式 |
|------|--------|--------|----------|
| `patterns` | `List[str]` | `List[Annotated[str, AfterValidator(validate_str_length())]]` | 模式 A：每个模式字符串长度 ≤ 200 |

---

### 6.8 调优策略接口：`msmodelslim/core/tune_strategy/interface.py`

**修改原因**：`AccuracyExpectation.target` 和 `tolerance` 使用 Pydantic 原生 `gt`/`ge` 约束，但这些约束在错误信息中不包含字段名，导致用户难以定位异常字段。改用自定义 AfterValidator 可输出包含字段名的错误信息。

**修改动作**：

| 字段 | 修改前 | 修改后 | 修改模式 |
|------|--------|--------|----------|
| `target` | `Decimal = Field(gt=Decimal('0'))` | `Annotated[Decimal, AfterValidator(greater_than_zero)] = Field(...)` | 模式 B：错误信息含字段名 |
| `tolerance` | `Decimal = Field(ge=Decimal('0'))` | `Annotated[Decimal, AfterValidator(in_range(min_val=0))] = Field(...)` | 模式 B |

---

### 6.9 调优策略配置构建：`msmodelslim/core/tune_strategy/common/config_builder/`

**修改原因**：`TuningSearchSpace.allowed_datasets` 和 `StructureConfig.exclude` 中的字符串元素无长度校验，可能注入超长字符串。

**修改动作**：

| 文件 | 字段 | 修改前 | 修改后 | 修改模式 |
|------|------|--------|--------|----------|
| `quantization_config.py` | `allowed_datasets` | `Optional[List[str]]` | `Optional[List[Annotated[str, AfterValidator(validate_str_length())]]]` | 模式 A |
| `expert_experience.py` | `StructureConfig.exclude` | `Optional[List[str]]` | `Optional[List[Annotated[str, AfterValidator(validate_str_length())]]]` | 模式 A |

---

### 6.10 Processor 配置（统一模式）

**修改原因**：所有 ProcessorConfig 的 `include`/`exclude` 字段（层匹配模式列表）和数值参数字段缺乏统一校验。用户可写入超长模式字符串、负数数值等非法值，导致下游匹配/计算异常。

#### include / exclude 字段（模式 A）

| 修改前 | 修改后 |
|--------|--------|
| `include: List[str] = Field(...)` 或 `Optional[List[str]] = None` | `include: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(...)` 或 `Optional[List[Annotated[str, AfterValidator(validate_str_length())]]] = None` |
| `exclude: List[str] = Field(...)` 或 `Optional[List[str]] = None` | 同上 |

#### 数值字段（模式 B）

| 文件 | 字段 | 修改前 | 修改后 |
|------|------|--------|--------|
| `processor/quant/autoround.py` | `AutoroundProcessorConfig.iters` | `int = Field(gt=0)` | `Annotated[int, AfterValidator(greater_than_zero)]` |
| `processor/anti_outlier/awq/processor.py` | `AWQProcessorConfig.n_grid` | `Annotated[int, Field(gt=0)]` | `Annotated[int, AfterValidator(greater_than_zero)]` |
| `processor/sparse/float_sparse.py` | `FloatSparseProcessorConfig.sparse_ratio` | `float = Field(ge=0.0, le=1.0)` | `Annotated[float, AfterValidator(in_range(0.0, 1.0))]` |
| `processor/adapt_rotation/stage1.py` | `AdaptRotationStage1ProcessorConfig.steps` | `int = Field(ge=1, le=1000)` | `Annotated[int, AfterValidator(in_range(1, 1000))]` |
| `processor/adapt_rotation/stage1.py` | `AdaptRotationStage1ProcessorConfig.max_samples` | `int = Field(ge=1, le=100000)` | `Annotated[int, AfterValidator(in_range(1, 100000))]` |
| `processor/adapt_rotation/stage1.py` | `layer_type` 列表元素 | `List[str]` | `List[Annotated[str, AfterValidator(validate_str_length())]]` |
| `processor/adapt_rotation/stage2.py` | `AdaptRotationStage2ProcessorConfig.max_tp_size` | `int = Field(ge=1, le=64)` | `Annotated[int, AfterValidator(in_range(1, 64))]` |

#### 涉及的完整 Processor 文件清单

| # | 文件路径 | include/exclude 校验 | 数值字段校验 |
|---|----------|---------------------|-------------|
| 1 | `processor/quant/linear.py` | 模式 A | - |
| 2 | `processor/quant/attention.py` | 模式 A | - |
| 3 | `processor/quant/autoround.py` | 模式 A | 模式 B: iters |
| 4 | `processor/quant/fa3/processor.py` | 模式 A | - |
| 5 | `processor/anti_outlier/smooth_quant/processor.py` | 模式 A | - |
| 6 | `processor/anti_outlier/awq/processor.py` | 模式 A | 模式 B: n_grid |
| 7 | `processor/anti_outlier/iter_smooth/processor.py` | 模式 A | - |
| 8 | `processor/anti_outlier/flex_smooth/processor.py` | 模式 A | - |
| 9 | `processor/sparse/float_sparse.py` | 模式 A | 模式 B: sparse_ratio |
| 10 | `processor/flat_quant/flat_quant.py` | 模式 A | - |
| 11 | `processor/kv_smooth/processor.py` | 模式 A | - |
| 12 | `processor/quarot/online_quarot/online_quarot.py` | 模式 A | - |
| 13 | `processor/adapt_rotation/stage1.py` | 模式 A | 模式 B: steps, max_samples |
| 14 | `processor/adapt_rotation/stage2.py` | - | 模式 B: max_tp_size |
| 15 | `processor/analysis/unary_operator/processor.py` | 模式 A (patterns) | - |
| 16 | `processor/analysis/binary_operator/processor.py` | 模式 A (patterns) | - |
| 17 | `processor/analysis/binary_operator_layer_wise/processor.py` | 模式 A (quant_modules) | - |
| 18 | `processor/analysis/binary_operator_model_wise/processor.py` | 模式 A (quant_modules) | - |

---

### 6.11 Session 配置：`msmodelslim/quant/session/session.py`

**修改原因**：`W8A8ProcessorConfig`、`W8A8DynamicProcessorConfig`、`W8A8TimeStepProcessorConfig` 的 `disable_names` 字段原类型为裸 `list`，无元素类型校验，可混入非字符串元素。

**修改动作**：

| 类 | 字段 | 修改前 | 修改后 | 修改模式 |
|----|------|--------|--------|----------|
| `W8A8ProcessorConfig` | `disable_names` | `list` | `List[Annotated[str, AfterValidator(validate_str_length())]] = Field(default_factory=list)` | 模式 A |
| `W8A8DynamicProcessorConfig` | `disable_names` | `list` | 同上 | 模式 A |
| `W8A8TimeStepProcessorConfig` | `disable_names` | `list` | 同上 | 模式 A |

---

### 6.12 测试：`test/cases/utils/validation/test_value.py`

**修改原因**：新增校验函数需要对应的单元测试覆盖。

**修改动作**：

| 操作 | 测试用例 | 说明 |
|------|---------|------|
| **新增** | `test_allow_empty_list` | 5 个参数化用例：空列表、非空列表、字符串、int、None |
| **新增** | `test_allow_empty_dict` | 6 个参数化用例：空字典、非空字典、字符串、int、None、列表 |
| **新增** | `test_at_least_one_key` | 5 个参数化用例：单键、多键、空字典、字符串、None |
| **新增** | `test_in_range` | 10 个参数化用例：范围内、边界值、无下界、无上界、越界、类型错误 |
| **移除** | `test_is_boolean` | 8 个用例随 `is_boolean` 函数移除 |
| **修改** | `test_greater_than_zero` | 错误信息断言从 `"int or float"` 改为 `"int/float/Decimal"` |

---

### 6.13 文档：`docs/zh/feature_guide/quick_quantization_v1/usage.md`

**修改原因**：SR 需求要求"补全校验规则反映到配置文档"，需在使用指南中说明 metadata 字段及其校验规则。

**修改动作**：新增 metadata 字段详解章节（约 77 行），包含：
- metadata 各字段说明表（config_id, score, label, verified_model_types, verified_tags）
- label 子字段说明表（w_bit, a_bit, is_sparse, kv_cache）
- 校验规则说明（字符串长度、数值范围、空值支持、额外字段）
- 校验行为说明（一次性检查所有字段）
- 配置示例
- 注意事项
