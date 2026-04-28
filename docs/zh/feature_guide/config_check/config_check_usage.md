---
toc_depth: 3
---
# 配置校验使用说明

## 简介

配置校验功能面向需要对量化配置 YAML 文件进行格式验证的用户。本功能通过内部接口对量化配置文件进行校验，确保配置格式正确、参数合法，帮助用户在量化执行前发现并定位配置问题。

## 功能介绍

### 功能说明

配置校验功能用于验证量化配置 YAML 文件的格式是否符合要求，包括：

- **结构校验**：验证配置文件是否为有效的 YAML 格式，是否为字典结构
- **类型校验**：验证各配置字段的类型是否正确（字符串、数值、列表、字典等）
- **值域校验**：验证数值字段是否在允许范围内（如必须大于 0、范围限制等）
- **长度校验**：验证字符串字段长度是否超过限制（不超过 200 字符）
- **额外字段校验**：验证 extra='forbid' 模型中是否存在未定义字段

### 输出格式

配置校验结果以表格形式输出到终端，包含以下列：

| 列名 | 说明 |
|------|------|
| type | 错误类型（固定为 error） |
| loc | 错误字段路径（点分隔，如 spec.dataset） |
| msg | 错误消息描述 |

**校验通过示例**：

```
2026-05-12 10:21:13 - msmodelslim - INFO - PASSED
```

**校验失败示例**：

```
2026-05-12 10:21:14 - msmodelslim - ERROR - FAILED, 3 errors
2026-05-12 10:21:14 - msmodelslim - ERROR - type   loc                                          msg
2026-05-12 10:21:14 - msmodelslim - ERROR - error  spec.process.linear_quant.qconfig.act.dtype  Input should be 'float', 'int8', 'int4', 'mxfp8', 'mxfp4', 'fp8_e4m3' or 'placeholder'
2026-05-12 10:21:14 - msmodelslim - ERROR - error  spec.process.linear_quant.include            Input should be a valid list
2026-05-12 10:21:14 - msmodelslim - ERROR - error  spec.save.ascendv1_saver.part_file_size      part_file_size must be greater than or equal to 0, got -5
```

校验会一次性检查所有字段，返回所有发现的格式错误。

## 调用方式

配置校验功能通过内部接口调用，无需命令行工具：

```python
import msmodelslim
from msmodelslim.app.config_check.application import ConfigCheckApplication
from msmodelslim.infra.logging_config_check_result_displayer import LoggingConfigCheckResultDisplayer

app = ConfigCheckApplication()
result = app.check_quant_config("/path/to/config.yaml")

displayer = LoggingConfigCheckResultDisplayer()
displayer.display_result(result)

# result.passed: bool - 校验是否通过
# result.errors: List[ConfigCheckError] - 错误列表
#   - error_type: str - 错误类型
#   - location: str - 错误字段路径
#   - message: str - 错误消息
```

### 返回值说明

| 字段 | 类型 | 说明 |
|------|------|------|
| passed | bool | 校验是否通过 |
| config_path | str | 配置文件路径 |
| errors | List[ConfigCheckError] | 错误列表（通过时为空） |

ConfigCheckError 字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| error_type | str | 错误类型（固定为 "error"） |
| location | str | 错误字段路径（如 "spec.dataset"） |
| message | str | 错误消息描述 |
| suggestion | str | 修复建议 |

## 使用示例

### 示例1：校验正常配置文件

```python
import msmodelslim
from msmodelslim.app.config_check.application import ConfigCheckApplication

app = ConfigCheckApplication()
result = app.check_quant_config("lab_practice/qwen3/qwen3-8b-w8a8s.yaml")
print(f"passed: {result.passed}")  # True
```

### 示例2：校验异常配置文件（多个错误）

```python
import msmodelslim
from msmodelslim.app.config_check.application import ConfigCheckApplication
from msmodelslim.infra.logging_config_check_result_displayer import LoggingConfigCheckResultDisplayer

app = ConfigCheckApplication()
result = app.check_quant_config("/path/to/invalid.yaml")

displayer = LoggingConfigCheckResultDisplayer()
displayer.display_result(result)
```

### 示例3：程序化获取错误信息

```python
import msmodelslim
from msmodelslim.app.config_check.application import ConfigCheckApplication

app = ConfigCheckApplication()
result = app.check_quant_config("/path/to/config.yaml")

if not result.passed:
    for err in result.errors:
        print(f"Field: {err.location}")
        print(f"  Error: {err.message}")
```

## 常见问题

**Q1：配置校验通过但量化执行失败？**

配置校验仅验证配置文件的格式和基础参数合法性，不验证量化配置的语义正确性（如算法参数组合是否合理、模型是否支持等）。如量化执行失败，请参考量化执行日志进一步排查。

**Q2：校验发现的错误信息如何理解？**

- `loc` 列显示错误字段的完整路径，使用点号分隔（如 `spec.process.linear_quant.qconfig.act.dtype`）
- `msg` 列显示具体的错误描述

**Q3：校验能发现所有错误吗？**

校验会一次性检查所有配置字段，返回所有发现的格式错误。但不验证配置的语义正确性。

## 注意事项

1. **配置文件格式**：配置文件必须是有效的 YAML 格式，且为字典结构
2. **路径正确性**：确保配置文件路径存在且可读
3. **字段大小写**：部分字段名大小写敏感（如 `apiversion`），请严格按照配置文档书写
4. **校验范围**：配置校验仅验证格式，不保证量化执行的正确性

## 相关文档

- [一键量化完整指南](../quick_quantization_v1/usage.md)
- [量化配置协议详解](../quick_quantization_v1/usage.md#量化配置协议详解)
