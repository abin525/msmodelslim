# 量化配置校验规则补全 — 需求开发分析报告（9 维度）

> commit: `8dfc170` — `[feature] add standalone config validation script and clean up framework integration`
> 需求文档: `新增需求.md`（SR + AR）

---

## 1. 需求摘要

**为 msModelSlim 量化配置补全参数校验规则，提供独立的配置格式校验命令行工具，输出通过/不通过结论并定位异常点。**

## 2. 9 维度分析结论表

| 维度 | 核心结论 |
|------|----------|
| 场景用例 | 模型使用者/模型专家在执行量化前校验 YAML 配置合法性，前置已有模型和配置文件 |
| 接口契约 | 独立 CLI `python config_check.py <path>`，参数仅 config_paths（必选，路径列表），无安全风险（只读文件） |
| 应用业务流程 | 新增独立校验脚本，不修改现有 Application 流程，属于前置校验步骤 |
| 领域与基础设施 | 修改 `utils/validation/`、`processor/`、`core/practice/`、`core/quant_service/`、`core/tune_strategy/` 等模块的 Pydantic 校验规则 |
| 领域协议设计 | 无新增协议，复用 Pydantic BaseModel + AfterValidator 模式，属于通用机制增强 |
| 领域组件设计 | 无新增 Processor/Runner 组件，仅增强现有组件配置的校验约束 |
| 基础设施诉求 | 无外部系统交互，纯本地文件校验 |
| 技术选型 | Pydantic AfterValidator（已有模式）+ yaml.safe_load（已有选择），独立脚本内联 Pydantic 模型 |
| 执行耗时 | 校验为秒级操作，对量化主流程无时间影响 |

---

## 3. 详细分析

### 3.1 场景用例分析

| 维度 | 结论 |
|------|------|
| 角色 | **模型使用者**（使用已验证方案量化部署）和**模型专家**（设计量化方案，需验证配置格式） |
| 前置 | 已下载模型、已编写 YAML 量化配置文件（如 Qwen3-30B 的 W8A8 配置） |
| 当前 | 校验配置文件格式是否合法，获取通过/不通过结论及异常定位 |
| 后续 | 校验通过后执行 `msmodelslim quant` 一键量化；校验失败则根据异常点修正配置 |
| CLI/调用链 | `python config_check.py <config_yaml_path> [<config_yaml_path2> ...]`，独立脚本，无需安装 msmodelslim |

### 3.2 接口契约分析

| 参数 | 类型 | 必选 | 默认值 | 安全风险 | 校验方式 |
|------|------|------|--------|----------|----------|
| config_paths | List[str] (nargs='+') | 是 | 无 | 只读文件打开，无路径遍历写入风险 | `open(path, 'r')` + `yaml.safe_load` |
| --help | flag | 否 | 无 | 无 | argparse 内置 |

**安全分析**：脚本仅执行 `open(config_path, 'r')` 和 `yaml.safe_load()`，不写入文件、不执行代码、不导入 msmodelslim 包。安全风险极低。

**兼容性**：独立脚本不修改现有 CLI（`cli/__main__.py`），无兼容性约束。

### 3.3 应用业务流程分析

| 维度 | 结论 |
|------|------|
| 目标 Application | **不修改**现有 Application，新增独立脚本 `config_check.py` |
| 流程变化 | 无。校验工具在量化流程之外独立运行 |
| 编排变化 | 无。不与 QuantService/Runner/Processor 交互 |
| 状态管理 | 无新增 Context 状态字段 |

**关键设计决策**：commit 信息明确记录 "Remove CLI/APP framework integration code"，即从最初的设计（作为 msmodelslim check 子命令集成）回退为独立脚本。这降低了耦合度，但牺牲了框架内的一致性。

### 3.4 领域与基础设施影响分析

| 模块 | 路径 | 是否涉及 | 操作 | 具体变化 |
|------|------|----------|------|----------|
| CLI | `cli/` | 否 | - | 独立脚本，不走框架 CLI |
| Application | `app/` | 否 | - | - |
| QuantService | `core/quant_service/modelslim_v1/` | **是** | 修改 | `quant_config.py`：`PriorStageConfig` 加 `extra='forbid'`，`ModelslimV1ServiceConfig` 加 `extra='forbid'`，`dataset` 字段加 `validate_str_length(max_len=4096)` |
| Runner | `core/runner/` | 否 | - | - |
| Processor | `processor/` | **是** | 修改 | 所有 ProcessorConfig 的 `include`/`exclude` 字段加 `validate_str_length()`，数值字段改用 `in_range()`/`greater_than_zero()` |
| Quantizer | `core/quantizer/` | 否 | - | - |
| Observer | `core/observer/` | 否 | - | - |
| IR | `ir/` | 否 | - | - |
| Format | `core/quant_service/modelslim_v1/save/` | **是** | 修改 | `ascendv1.py`/`mindie_format.py`：`part_file_size` 加 `in_range(min_val=0)` |
| Context | `core/context/` | 否 | - | - |
| Practice | `core/practice/` | **是** | 修改 | `interface.py`：`Metadata.config_id` 加 `validate_str_length()`，`score` 加 `in_range(min_val=0)`，`verified_model_types` 列表元素加 `validate_str_length()` |
| TuneStrategy | `core/tune_strategy/` | **是** | 修改 | `interface.py`：`AccuracyExpectation.target`/`tolerance` 改用 `greater_than_zero`/`in_range(min_val=0)`；`config_builder/` 中 `allowed_datasets` 和 `StructureConfig.exclude` 加字符串长度校验 |
| ModelAdapter | `model/` | 否 | - | - |
| Infra | `infra/` | 否 | - | - |
| Graph | `core/graph/` | 否 | - | - |
| AnalysisService | `core/analysis_service/` | **是** | 修改 | `interface.py`：`AnalysisResult.patterns` 加 `validate_str_length()` |

**通用机制变更**：
- `utils/validation/value.py`：新增 `allow_empty_list`、`allow_empty_dict`、`at_least_one_key`、`in_range`；移除 `is_boolean`；`validate_str_length` 默认 `max_len` 从 300 改为 200；`greater_than_zero` 新增 `Decimal` 类型支持
- `utils/validation/pydantic.py`：新增对应 Pydantic AfterValidator 包装器；移除 `is_boolean` 包装器

### 3.5 领域协议设计

| 维度 | 结论 |
|------|------|
| 协议类型 | **无新增协议**。属于通用机制（utils/validation）增强 |
| 接口类 | 不涉及 |
| 关键方法 | `validate_str_length(max_len=200)`, `in_range(min_val, max_val)`, `greater_than_zero`, `allow_empty_list`, `allow_empty_dict`, `at_least_one_key` |
| 插件组 | 不涉及 |
| 配置类 | 不涉及新增配置类 |
| 后续扩展 | 未来可能新增 `validate_ipv4`/`validate_ipv6`（AR 需求提到 IP 校验但当前未实现）、`validate_url` 等校验器 |

### 3.6 领域组件设计

| 维度 | 结论 |
|------|------|
| 触发条件 | 不涉及新组件 |
| 分布式支持 | 不涉及 |
| 数据依赖 | 不涉及 |
| 硬件要求 | 不涉及 |
| 结构前提 | 不涉及 |
| 前置 Processor | 不涉及 |
| 后置 Processor | 不涉及 |

本次变更为纯校验规则增强，不涉及新组件或组件行为变化。

### 3.7 基础设施诉求分析

| 维度 | 结论 |
|------|------|
| 外部系统 | **无**。独立脚本仅依赖 Python 标准库 + pydantic + PyYAML |
| 输入数据 | YAML 配置文件（本地文件） |
| 输出数据 | 终端输出 PASS/FAIL + 错误表格 |
| 新增 Infra | 无 |
| 安全边界 | 脚本入口处 `open()` + `yaml.safe_load()`，符合设计说明书 4.5.4 基础设施安全设计 |

### 3.8 技术选型分析

| 技术点 | 备选方案 | 推荐方案 | 选择依据 | 可靠性保障 |
|--------|----------|----------|----------|------------|
| 校验框架 | Pydantic BaseModel, jsonschema, cerberus | **Pydantic BaseModel + AfterValidator** | 已有选择（设计说明书 4.3.3），类型安全，支持 YAML 序列化 | Pydantic 内置 ValidationError，错误信息含 loc/type/ctx |
| 配置加载 | yaml.safe_load, yaml.load | **yaml.safe_load** | 安全（设计说明书 4.5.4），禁止代码执行 | Python 标准库内置安全保证 |
| 独立脚本模式 | 框架内 CLI 子命令, 独立脚本 | **独立脚本** | commit 信息明确：移除框架集成代码，保持零依赖 | 单文件可复制使用，无安装要求 |
| 错误定位 | 简单字符串匹配, Pydantic loc 路径 | **Pydantic loc 路径 + field_suggestions 映射** | 支持精确到字段级别的异常定位 | `_lookup_suggestion()` 支持通配符和前缀匹配 |

### 3.9 执行耗时分析

| 阶段 | 现有典型耗时 | 需求影响 | 说明 |
|------|-------------|----------|------|
| 模型加载 | 分钟级 | 无 | 校验不涉及模型加载 |
| 最佳实践匹配 | 秒级 | 无 | - |
| 校准数据加载 | 秒级~分钟级 | 无 | - |
| Processor 执行 | 分钟级~小时级 | 无 | - |
| 权重保存 | 分钟级 | 无 | - |
| 精度评测 | 小时级 | 无 | - |
| **配置校验（新增）** | - | **秒级** | `yaml.safe_load` + Pydantic `model_validate`，纯 CPU 计算 |

---

## 4. 开发清单

### P0（已完成，在 commit 8dfc170 中）

| 文件 | 操作 | 变更 |
|------|------|------|
| `config_check.py` | **新增** | 独立校验脚本，611 行，含 Pydantic 模型定义、错误提取、CLI 入口 |
| `msmodelslim/utils/validation/value.py` | 修改 | 新增 `allow_empty_list`、`allow_empty_dict`、`at_least_one_key`、`in_range`；移除 `is_boolean`；`validate_str_length` 默认 max_len 200；`greater_than_zero` 支持 Decimal |
| `msmodelslim/utils/validation/pydantic.py` | 修改 | 新增对应 AfterValidator 包装器；移除 `is_boolean`；`validate_str_length` 默认 max_len 200 |
| `test/cases/utils/validation/test_value.py` | 修改 | 新增 `test_allow_empty_list`、`test_allow_empty_dict`、`test_at_least_one_key`、`test_in_range`；移除 `test_is_boolean` |

### P0（已完成，校验规则应用到各模块）

| 文件 | 变更 |
|------|------|
| `msmodelslim/core/practice/interface.py` | `Metadata` 字段加长度/范围校验 |
| `msmodelslim/core/quant_service/modelslim_v1/quant_config.py` | `PriorStageConfig`/`ModelslimV1ServiceConfig` 加 `extra='forbid'`，`dataset` 加长度校验 |
| `msmodelslim/core/analysis_service/interface.py` | `AnalysisResult.patterns` 加长度校验 |
| `msmodelslim/core/tune_strategy/interface.py` | `AccuracyExpectation` 改用 `greater_than_zero`/`in_range` |
| `msmodelslim/core/tune_strategy/common/config_builder/` | `allowed_datasets`/`StructureConfig.exclude` 加长度校验 |
| `processor/` 下 15+ 个 Processor | `include`/`exclude` 加 `validate_str_length()`，数值字段改用 `in_range()` |
| `core/quant_service/modelslim_v1/save/ascendv1.py` | `part_file_size` 加 `in_range(min_val=0)` |
| `core/quant_service/modelslim_v1/save/mindie_format.py` | `part_file_size` 加 `in_range(min_val=0)` |
| `msmodelslim/quant/session/session.py` | `disable_names` 加 `validate_str_length()` |

### P1（文档，已完成）

| 文件 | 变更 |
|------|------|
| `docs/zh/feature_guide/quick_quantization_v1/usage.md` | 新增 metadata 字段详解、校验规则说明、配置示例 |

### P2（待完成，AR 需求中提及但未实现）

| 项目 | 说明 |
|------|------|
| IP 地址校验（IPv4/IPv6） | AR 需求明确要求，当前未实现 |
| 额外字段允许/禁止控制 | 部分 Config 已加 `extra='forbid'`，但未全局统一 |
| 框架内 CLI 子命令集成 | commit 移除了框架集成，但 SR 需求提到 `msmodelslim check --practice --config_path` 命令 |

---

## 5. 风险与待确认点

| # | 风险/待确认 | 说明 |
|---|------------|------|
| 1 | **独立脚本 vs 框架集成** | commit 移除了框架集成代码，但 SR 验收标准提到 `msmodelslim check --practice --config_path` 命令。文档中也引用了此命令。需确认是否需要恢复框架内 `check` 子命令 |
| 2 | **IP 校验未实现** | AR 需求明确要求"IP 是否同时支持 IPv4 和 IPv6"，当前代码无 IP 校验能力。需确认优先级和排期 |
| 3 | **`config_check.py` 与框架内 Pydantic 模型同步** | 独立脚本内联了 Pydantic 模型（V0QuantConfig、V1QuantConfig 等），与 `msmodelslim/core/` 下的模型定义存在重复。未来修改一处需同步修改另一处，存在不一致风险 |
| 4 | **`extra='forbid'` 的影响范围** | `PriorStageConfig` 和 `ModelslimV1ServiceConfig` 新增 `extra='forbid'`，可能导致现有用户配置中包含未定义字段时校验失败。需确认这是预期行为（AR："应仔细辨别是否允许额外字段"） |
| 5 | **`validate_str_length` 默认值从 300 改为 200** | 可能导致现有配置中长度在 200-300 之间的字符串校验失败。需确认是否有向后兼容影响 |
| 6 | **`is_boolean` 被移除** | Pydantic 原生支持 `bool` 类型校验，移除 `is_boolean` 是正确的。但需确认无外部代码依赖此函数 |
