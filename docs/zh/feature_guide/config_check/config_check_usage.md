---
toc_depth: 3
---
# 配置校验使用说明

## 简介

配置校验功能面向需要对量化配置 YAML 文件进行格式验证的用户。本功能通过命令行工具对量化配置文件进行校验，确保配置格式正确、参数合法，帮助用户在量化执行前发现并定位配置问题。

## 功能介绍

### 功能说明

配置校验功能用于验证量化配置 YAML 文件的格式是否符合要求，包括：

- **结构校验**：验证配置文件是否为有效的 YAML 格式，是否为字典结构
- **类型校验**：验证各配置字段的类型是否正确（字符串、数值、列表、字典等）
- **值域校验**：验证数值字段是否在允许范围内（如必须大于 0、范围限制等）
- **长度校验**：验证字符串字段长度是否超过限制（不超过 200 字符）
- **安全校验**：验证 IP/主机地址格式是否合法（支持 IPv4 和 IPv6）

### 校验规则

配置校验功能对量化配置文件执行以下校验规则：

| 校验项 | 校验规则 | 错误示例 |
|--------|----------|----------|
| 字符串长度 | 字符串长度不超过 200 字符 | `config_id` 长度为 250 字符 |
| 数值非负 | 数值字段必须大于 0 | `w_bit: 0` 或 `score: -10` |
| 数值范围 | 部分字段有上下界限制 | `score: -5`（必须 >= 0） |
| 空列表支持 | 部分列表字段允许为空 | `verified_model_types: []`（允许） |
| 空字典支持 | 部分字典字段允许为空 | `verified_tags: {}`（允许） |
| IP 地址格式 | 支持 IPv4 和 IPv6 格式 | `host: "999.999.999.999"`（非法） |
| 额外字段 | 允许额外字段扩展 | 未定义字段不会被拒绝 |

### 输出格式

配置校验结果以统一日志格式输出到终端，包含以下信息：

**校验通过示例**：

```bash
2026-04-28 13:35:40 - msmodelslim - INFO - ================================================================================
2026-04-28 13:35:40 - msmodelslim - INFO - Config Validation Result
2026-04-28 13:35:40 - msmodelslim - INFO - ================================================================================
2026-04-28 13:35:40 - msmodelslim - INFO - Config path: /path/to/config.yaml
2026-04-28 13:35:40 - msmodelslim - INFO - Status: PASSED
2026-04-28 13:35:40 - msmodelslim - INFO - ================================================================================
```

**校验失败示例**：

```bash
2026-04-28 13:36:02 - msmodelslim - INFO - ================================================================================
2026-04-28 13:36:02 - msmodelslim - INFO - Config Validation Result
2026-04-28 13:36:02 - msmodelslim - INFO - ================================================================================
2026-04-28 13:36:02 - msmodelslim - INFO - Config path: /path/to/config.yaml
2026-04-28 13:36:02 - msmodelslim - ERROR - Status: FAILED
2026-04-28 13:36:02 - msmodelslim - ERROR - --------------------------------------------------------------------------------
2026-04-28 13:36:02 - msmodelslim - ERROR -   Code: 203, Message: score must be greater than or equal to 0, got -10.0
TIP: Please check the score to ensure it is >= 0
2026-04-28 13:36:02 - msmodelslim - INFO - ================================================================================
```

**注意**：当前校验实现会在遇到第一个错误时停止，不会继续校验其他字段。

错误信息包含：

- **Code**：错误代码，便于定位问题类型
- **Message**：错误详细描述，指出具体字段和问题
- **TIP**：修复建议，指导用户如何解决问题

## 命令格式

配置校验功能通过命令行方式启动，可以通过如下命令运行：

```bash
msmodelslim check practice --config_path <CONFIG_PATH>
```

### 参数说明

| 参数名称 | 解释 | 是否可选 | 说明 |
|----------|------|----------|------|
| practice | 校验子命令 | 必选 | 指定校验 practice 配置文件 |
| --config_path | 配置文件路径 | 必选 | Practice 配置 YAML 文件的路径 |

## 使用示例

### 示例1：校验正常配置文件

校验一个格式正确的量化配置文件：

```bash
msmodelslim check practice --config_path /path/to/qwen3-8b-w8a8s.yaml
```

输出结果：

```bash
2026-04-28 13:35:40 - msmodelslim - INFO - ================================================================================
2026-04-28 13:35:40 - msmodelslim - INFO - Config Validation Result
2026-04-28 13:35:40 - msmodelslim - INFO - ================================================================================
2026-04-28 13:35:40 - msmodelslim - INFO - Config path: /path/to/qwen3-8b-w8a8s.yaml
2026-04-28 13:35:40 - msmodelslim - INFO - Status: PASSED
2026-04-28 13:35:40 - msmodelslim - INFO - ================================================================================
```

返回码：`0`（表示校验通过）

### 示例2：校验异常配置文件（负值错误）

校验一个包含负值 score 的配置文件：

```bash
msmodelslim check practice --config_path /path/to/invalid_config.yaml
```

配置文件内容：

```yaml
apiversion: modelslim_v0
metadata:
  config_id: test-config
  score: -10  # 错误：score 不能为负值
```

输出结果：

```bash
2026-04-28 13:36:02 - msmodelslim - INFO - ================================================================================
2026-04-28 13:36:02 - msmodelslim - INFO - Config Validation Result
2026-04-28 13:36:02 - msmodelslim - INFO - ================================================================================
2026-04-28 13:36:02 - msmodelslim - INFO - Config path: /path/to/invalid_config.yaml
2026-04-28 13:36:02 - msmodelslim - ERROR - Status: FAILED
2026-04-28 13:36:02 - msmodelslim - ERROR - --------------------------------------------------------------------------------
2026-04-28 13:36:02 - msmodelslim - ERROR -   Code: 203, Message: score must be greater than or equal to 0, got -10.0
TIP: Please check the score to ensure it is >= 0
2026-04-28 13:36:02 - msmodelslim - INFO - ================================================================================
```

返回码：`1`（表示校验失败）

### 示例3：校验异常配置文件（字符串超限）

校验一个包含超长 config_id 的配置文件：

```bash
msmodelslim check practice --config_path /path/to/long_config.yaml
```

配置文件内容：

```yaml
apiversion: modelslim_v0
metadata:
  config_id: "this_is_a_very_long_config_id_that_exceeds_200_characters_limit..."
  score: 90
```

输出结果：

```bash
2026-04-28 13:36:03 - msmodelslim - INFO - ================================================================================
2026-04-28 13:36:03 - msmodelslim - INFO - Config Validation Result
2026-04-28 13:36:03 - msmodelslim - INFO - ================================================================================
2026-04-28 13:36:03 - msmodelslim - INFO - Config path: /path/to/long_config.yaml
2026-04-28 13:36:03 - msmodelslim - ERROR - Status: FAILED
2026-04-28 13:36:03 - msmodelslim - ERROR - --------------------------------------------------------------------------------
2026-04-28 13:36:03 - msmodelslim - ERROR -   Code: 204, Message: The length of config_id should be less than 200.
TIP: Please make sure the config_id is not longer than 200 characters.
2026-04-28 13:36:03 - msmodelslim - INFO - ================================================================================
```

### 示例4：校验异常配置文件（多个字段错误）

校验一个包含多个字段错误的配置文件：

```bash
msmodelslim check practice --config_path /path/to/multi_field_errors.yaml
```

**注意**：当前校验实现会在遇到第一个错误时停止，不会继续校验其他字段。如需发现所有错误，请修复第一个错误后重新校验。

输出示例（显示第一个发现的错误）：

```bash
2026-04-28 13:36:04 - msmodelslim - ERROR - Status: FAILED
2026-04-28 13:36:04 - msmodelslim - ERROR - --------------------------------------------------------------------------------
2026-04-28 13:36:04 - msmodelslim - ERROR -   Code: 203, Message: score must be greater than or equal to 0...
```

## 常见错误及修复建议

### 错误代码对照表

| 错误代码 | 错误类型 | 错误说明 | 常见场景 | 修复建议 |
|----------|----------|----------|----------|----------|
| 203 | SchemaValidateError | 参数校验失败 | score、w_bit、a_bit 等数值字段为负值或零 | 检查数值字段，确保值符合校验规则（如大于0） |
| 204 | SecurityError | 安全风险 | config_id 等字符串字段超过 200 字符、路径安全问题 | 缩短字符串长度、检查路径安全性 |

**错误类型说明**：

- **SchemaValidateError (203)**：参数模式校验失败，表示配置字段值不符合预定义的校验规则，如数值范围、类型约束等
- **SecurityError (204)**：潜在安全风险，表示配置内容可能存在安全隐患，如字符串超长、路径非法等

### 常见问题

**Q1：配置校验通过但量化执行失败？**

配置校验仅验证配置文件的格式和基础参数合法性，不验证量化配置的语义正确性（如算法参数组合是否合理、模型是否支持等）。如量化执行失败，请参考量化执行日志进一步排查。

**Q2：缺少必填字段时报什么错？**

部分字段有默认值（如 `apiversion` 默认为 `"Unknown"`），不会报错。对于必须有值的字段（如 `metadata`），如果缺失会报类型错误。

**Q3：如何判断校验是否通过？**

- 终端输出 `Status: PASSED` 表示校验通过
- 终端输出 `Status: FAILED` 表示校验失败
- 命令返回码 `0` 表示通过，返回码 `1` 表示失败

## 注意事项

1. **配置文件格式**：配置文件必须是有效的 YAML 格式，且为字典结构（不能是列表或单个值）
2. **路径正确性**：确保配置文件路径存在且可读
3. **字段大小写**：部分字段名大小写敏感（如 `apiversion`），请严格按照配置文档书写
4. **校验范围**：配置校验仅验证格式，不保证量化执行的正确性

## 相关文档

- [一键量化完整指南](../quick_quantization_v1/usage.md)
- [量化配置协议详解](../quick_quantization_v1/usage.md#量化配置协议详解)
- [自动调优配置协议说明](../auto_precision_tuning/configuration_protocols.md)
