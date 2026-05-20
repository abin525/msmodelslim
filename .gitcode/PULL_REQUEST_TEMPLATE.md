感谢您贡献的 Pull Request！  
在提交之前，请务必阅读 [CONTRIBUTING.md](https://gitcode.com/Ascend/msmodelslim/blob/master/docs/zh/appendix/CONTRIBUTING.md)。

Thanks for sending a pull request!  
BEFORE SUBMITTING, PLEASE READ [CONTRIBUTING.md](https://gitcode.com/Ascend/msmodelslim/blob/master/docs/zh/appendix/CONTRIBUTING.md).

---

## PR 标题 / PR Title

请使用以下前缀之一（与 CONTRIBUTING 一致）：  
Please use one of the following prefixes:

- `[Feature]` 新功能 / New feature
- `[Bugfix]` 缺陷修复 / Bug fix
- `[Doc]` 文档 / Documentation
- `[Test]` 测试 / Tests

**标题示例 / Example:** `[Feature] Add compressed-tensors export format`

---

## 1. 修改内容 / What Changed

> 请用条目列出**具体改动**，便于评审快速定位。删除不适用的条目。  
> List **concrete changes** so reviewers can navigate quickly. Remove items that do not apply.

-

### 1.1 变更摘要 / Summary

<!-- 1～3 句话说明本 PR 做了什么 / 1–3 sentences -->



### 1.2 变更范围（勾选涉及模块）/ Scope (check modules touched)

- [ ] `msmodelslim/core/`（量化服务 / runner / saver 等）
- [ ] `msmodelslim/processor/`
- [ ] `msmodelslim/format/`
- [ ] `msmodelslim/infra/`
- [ ] `msmodelslim/ir/`
- [ ] `msmodelslim/model/`（模型适配器）
- [ ] `config/` / YAML 示例
- [ ] `docs/`（用户文档 / 开发者文档）
- [ ] `test/` / UT
- [ ] 其它 / Other: <!-- 请填写路径 -->

### 1.3 主要改动点 / Main changes

<!-- 建议按「做了什么 → 影响什么」分条填写 -->


**详细说明（可选：API、配置项、行为差异）/ Details (API, config, behavior):**

-

### 1.4 背景与动机 / Why

<!-- 使用场景、问题现象、根因、替代方案等 -->

-

### 1.5 关联 Issue / Related issues

- Related: #<!-- issue 号 -->
- 无 / None

---

## 2. 面向用户的变更 / User-Facing Changes

> 指**任何**会影响使用者（CLI、YAML、API、导出格式、默认行为、文档对外描述等）的变更。若无，请明确写「无」。  
> Any change visible to users (CLI, YAML, API, export format, defaults, public docs). If none, state **None**.

- [ ] **本 PR 无面向用户的变更 / No user-facing changes**
- [ ] **本 PR 包含面向用户的变更 / This PR has user-facing changes**（请在下方填写 / fill below）

### 2.1 变更类型 / Change type

- [ ] 新增能力 / New capability
- [ ] 行为变更（含默认值）/ Behavior change (incl. defaults)
- [ ] 配置 / YAML 变更 / Config or YAML change
- [ ] CLI / 入口参数变更 / CLI or entrypoint change
- [ ] 导出产物格式变更 / Export artifact format change
- [ ] 破坏性变更 / **Breaking change**（必须说明迁移方式 / migration required）


### 2.2 文档是否已同步 / Docs updated

- [ ] 用户文档 / User docs: <!-- 路径 -->
- [ ] 开发者文档 / Developer docs: <!-- 路径 -->
- [ ] 无需更新（请说明）/ N/A: <!-- reason -->

---

## 3. 功能验证 / How This Was Tested

### 3.1 测试方式 / Test approach

- [ ] 仅依赖 CI / UT（见 3.2）
- [ ] 本地功能自验（见 3.3）
- [ ] 端到端量化 / 导出验证
- [ ] 其它 / Other: <!-- 说明 -->

### 3.2 单元测试 / Unit tests

- [ ] 已新增或更新 UT / Added or updated UT
- [ ] 未新增 UT（见下方原因）/ No UT added

**UT 说明 / UT notes:** <!-- 用例路径、覆盖点 -->

**未添加 UT 的原因（若适用）/ Reason if no UT:**

-

### 3.3 功能验证 (How was this patch tested?)

请确认CI已通过增量及存量的单元测试用例。
如果本次测试方式与常规单元测试不同，请详细说明您的测试步骤(最好提供完整的可复现的操作路径及关键截图)，以便Committer能够快速复现验证，也便于后续的维护。
如果未添加测试，请说明未添加的原因，以及为何难添加测试。

- [_] 功能自验
- [_] 本地自验截图(涉及个人标识符等敏感信息请注意脱敏)
- [_] 新增/变更内容是否已新增/适配UT测试用例看护

CI passed with new added/existing test.
If it was tested in a way different from regular unit tests, please clarify how you tested step by step, ideally copy and paste-able, so that other reviewers can test and check, and descendants can verify in the future.
If tests were not added, please describe why they were not added and/or why it was difficult to add.

- [_] Self-verification of the feature.
- [_] Screenshot of local self-verification (please anonymize any sensitive information such as personal identifiers)
- [_] Have new or modified unit test (UT) cases been added or adapted to cover the newly added or changed content?

---
## 4. 提交前 Checklist / Pre-merge Checklist

请在提交 PR 前逐项确认（不适用的项请标注 N/A）。  
Confirm before opening the PR (mark N/A where not applicable).

### 4.1 安全 / Security

> 涉及文件读写、网络、子进程、用户路径或导出产物时务必逐项确认。不适用请标 N/A。  
> Required when touching I/O, network, subprocesses, user-supplied paths, or export artifacts.
- [ ] **无敏感信息泄露**：PR 中未包含密钥、Token、密码、内网地址、个人标识等；截图/日志已脱敏  
      / No secrets, tokens, passwords, internal URLs, or PII in code, docs, or screenshots
- [ ] **路径安全**：读写路径经 `get_valid_read_path` / `get_valid_write_path` / `get_write_directory` 等校验，无目录穿越、任意写  
      / Paths validated; no path traversal or arbitrary file write
- [ ] **文件操作安全**：拷贝/读写使用 `safe_copy_file`、`json_safe_load` / `json_safe_dump`、`yaml_safe_*`、`file_safe_write` 等，并按需设置 `check_user_stat`、文件权限（如 `chmod` / `set_file_stat`）  
      / Safe I/O helpers used with appropriate permission checks
- [ ] **网络请求安全**（若适用）：URL 经 `build_safe_url` 构建，HTTP 使用 `safe_get` / `safe_post`，未拼接不可信 host/endpoint  
      / N/A or URLs built via `build_safe_url`; requests via `safe_get` / `safe_post`
- [ ] **命令与子进程安全**（若适用）：未使用不可信字符串拼接 shell；参数经 `validate_safe_identifier` / `build_safe_command` 等封装  
      / N/A or subprocess args sanitized via project shell helpers
- [ ] **输入校验**：新增/变更的对外配置、CLI、YAML 字段有类型与边界校验，错误信息不泄露系统内部路径或栈细节  
      / External inputs validated; errors do not expose internal paths or stack traces inappropriately
- [ ] **依赖与第三方**（若适用）：未引入已知高风险依赖；升级依赖已在 PR 说明中注明理由与影响  
      / N/A or dependency changes justified with security impact noted
- [ ] **安全相关 UT**（若适用）：路径/权限/非法输入等场景已补充或更新测试；无则说明原因  
      / N/A or security-related cases covered by UT
