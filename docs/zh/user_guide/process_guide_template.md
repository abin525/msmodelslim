# {{workflow_name}}流程指南

> **填写说明**：将 `{{workflow_name}}` 替换为流程名称；名称应明确表达要完成的操作。  
> **模板约定**：必选章节为“适用范围”“输入和交付件”“操作步骤”。标题含 `[OPTIONAL]` 的章节按需保留或删除；成稿时可删除全部“填写说明”提示。

## 1. 适用范围

{{applicable_scope}}

> **填写说明**：填写适用对象、适用场景和不适用场景。

## [OPTIONAL] 流程关系与前置条件

**上级流程**：{{parent_workflow}}  
**前置条件**：

- {{prerequisite_item_1}}
- {{prerequisite_item_2}}

**后续操作**：{{follow_up_action}}

> **填写说明**：说明本流程的上游来源、开始前必须满足的条件，以及流程通过后应执行的操作。

## 2. 输入和交付件

| 类型 | 名称 | 来源或保存位置 | 格式或约束 | 验收方式 |
| --- | --- | --- | --- | --- |
| 输入 | {{input_name}} | {{input_source}} | {{input_constraint}} | {{input_acceptance_method}} |
| 交付件 | {{deliverable_name}} | {{deliverable_location}} | {{deliverable_constraint}} | {{deliverable_acceptance_method}} |

> **填写说明**：逐项列出流程所需输入和最终交付件；每项均应可定位、可验证。

## 3. 操作步骤

### 步骤 {{step_number}}：{{step_name}}

> **填写说明**：按执行顺序重复本节。最小必选字段为“操作”和“输出”；其余字段按需填写。

**目标**：{{step_objective}}  

> **填写说明**（可选）：填写本步骤要达成的状态或解决的问题。

**输入**：{{step_input}}  

> **填写说明**（可选）：填写本步骤直接使用的文件、数据、配置、环境或上一步输出。

**执行前检查**：{{pre_execution_check}}  

> **填写说明**（可选）：填写开始操作前需要确认的条件；可替代集中式质量门禁中的对应检查。

**操作**：{{step_action}}  

> **填写说明**：填写可执行的具体动作；涉及命令、路径或参数时，应说明其用途和取值。

**输出**：{{step_output}}  

> **填写说明**：填写本步骤产生的文件、数据、状态变化或可供后续步骤使用的结果。

**通过条件**：{{step_acceptance_criteria}}  

> **填写说明**（可选）：填写可观察、可测量或可检查的完成标准；可替代集中式质量门禁中的对应条件。

**记录**：{{execution_record}}  

> **填写说明**（可选）：填写需留存的日志、配置、版本、测评结果或其他可追溯证据。

**失败处置**：{{failure_handling}}  

> **填写说明**（可选）：填写失败时的排查、重试、回退或升级动作；可替代集中式异常处理中的对应内容。

## [OPTIONAL] 质量门禁

- {{quality_gate}}

> **填写说明**：按需集中列出禁止继续执行或发布的条件。若所有质量条件已在各步骤的“执行前检查”和“通过条件”中体现，可删除本章节。

## [OPTIONAL] 异常处理

- {{exception_handling}}

> **填写说明**：按需集中列出异常定位、处理或回退路径。若所有异常处置已在各步骤的“失败处置”中体现，可删除本章节。

## [OPTIONAL] 案例列表

| 案例 | 简述 | 链接 |
| --- | --- | --- |
| {{case_name}} | {{case_summary}} | [{{case_link_text}}]({{case_link}}) |

> **填写说明**：仅做索引：名称 + 一句简述 + 可跳转超链接。详细内容放在目标文档中，不在本流程指南展开。

## [OPTIONAL] 术语

| 术语 | 简述 | 链接 |
| --- | --- | --- |
| {{term_name}} | {{term_summary}} | [{{term_link_text}}]({{term_link}}) |

> **填写说明**：仅做索引：术语名 + 一句简述 + 可跳转超链接。详细定义放在权威文档中，不在本流程指南展开。

## [OPTIONAL] 接口文档列表

| 接口或能力 | 简述 | 链接 |
| --- | --- | --- |
| {{interface_name}} | {{interface_summary}} | [{{interface_link_text}}]({{interface_link}}) |

> **填写说明**：仅做索引：接口或能力名 + 一句简述 + 可跳转超链接。协议细节放在权威文档中，不在本流程指南展开。

## [OPTIONAL] 流程总览

{{workflow_overview}}

```mermaid
flowchart LR
  stageA[阶段A] --> stageB[阶段B] --> stageC[阶段C]
```

> **填写说明**：按需给出阶段总览；鼓励使用 mermaid、流程图或其他示意图。将示例节点替换为实际阶段名，并补充输入输出与依赖关系。图不能替代“操作步骤”章节。勿在 mermaid 源码中使用 `{{placeholder}}`，花括号会被解析为节点形状语法。

## [OPTIONAL] 配置说明

{{configuration_description}}

> **填写说明**：按需说明关键配置项、配置文件位置和配置约束。

## [OPTIONAL] 安全说明

{{security_considerations}}

> **填写说明**：按需说明权限、可信代码、敏感数据、访问控制或其他安全限制。

## [OPTIONAL] 资源限制

{{resource_constraints}}

> **填写说明**：按需说明硬件、软件版本、存储、网络、时间、并发或容量限制。
