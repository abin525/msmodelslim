# msModelSlim 26.0.0 版本发布说明

发布日期：2026-04-30

## 1. 版本概述

msModelSlim 26.0.0 是 2026 Q1 的正式发布版本，面向大模型量化场景用户。相较于 `26.0.0-alpha.1`、`26.0.0.alpha02` 和 `26.0.0.beta.1` 阶段，本版本将前期能力进一步稳定化，完善文档并提升易用性。

本版本核心亮点如下：

- 继承并稳定化历史版本能力：AWQ、Rotation Tune、GPTQ、敏感层分析（含 Attention 结构）、自动调优、一键量化推荐场景优化、模型适配依赖预检、MXFP8 量化、多模态模型量化接入等。
- 补齐 Qwen/GLM 等系列模型适配能力与工具链可用性，帮助用户在统一工作流下完成量化、验证与部署准备。
- 新增 `pack fp4 to uint8` 能力，便于权重打包与存储传输（[#313](https://gitcode.com/Ascend/msmodelslim/pull/313)）。

## 2. 配套关系

| 软件/硬件 | 版本要求 |
| ---- | ---- |
| 产品型号 | Ascend NPU 环境 |
| 操作系统 | 仓库文档未单独声明固定发行版 |
| CANN版本 | 不依赖特定固定版本 |
| 驱动版本 | 和CANN版本配套 |
| 固件版本 | 和CANN版本配套 |
| Python版本 | 按 Ascend PyTorch 官方配套版本选择 |
| PyTorch版本 | 与具体模型有关，请参考相关模型资料 |
| 依赖三方库 | 与模型相关，重点关注 `transformers`等版本配套 |  

## 3. 新增特性

| 序号 | 特性名称 | 特性描述 | 关联Issue/PR |
| ---- | ---- | ---- | ---- |
| 1 | AWQ算法支持与离群值抑制能力增强 | 支持 AWQ 及相关离群值抑制场景，帮助用户在精度与效率之间取得更优平衡。 | [#179](https://gitcode.com/Ascend/msmodelslim/pull/179) |
| 2 | Rotation Tune/AdaptRotation支持 | 支持 Rotation Tune/AdaptRotation 量化能力，提升高难模型量化稳定性。 | [#150](https://gitcode.com/Ascend/msmodelslim/pull/150) |
| 3 | GPTQ算法能力完善 | 提供 GPTQ 算法支持及相关资料/参数完善，便于用户按目标场景选择权重量化策略。 | [#89](https://gitcode.com/Ascend/msmodelslim/pull/89)、[#257](https://gitcode.com/Ascend/msmodelslim/pull/257) |
| 4 | 量化精度自动调优能力 | 支持基于 vLLM-Ascend 与 AisBench 的量化精度自动调优，减少手工调参成本。 | [#104](https://gitcode.com/Ascend/msmodelslim/pull/104) |
| 5 | 一键量化推荐场景优化 | 优化一键量化推荐场景，提升开箱体验与配置命中率。 | [#163](https://gitcode.com/Ascend/msmodelslim/pull/163) |
| 6 | 敏感层分析能力增强 | 敏感层分析支持 Attention 结构，并补齐 `mse_layer_wise` 指标实现与说明。 | [#270](https://gitcode.com/Ascend/msmodelslim/pull/270)、[#359](https://gitcode.com/Ascend/msmodelslim/pull/359) |
| 7 | 模型适配依赖预检 | 支持模型适配依赖预检，帮助用户在量化前提前发现环境与依赖问题。 | [#211](https://gitcode.com/Ascend/msmodelslim/pull/211) |
| 8 | MXFP8量化支持 | 支持 MXFP8 量化，扩展不同精度策略下的适用场景。 | [#239](https://gitcode.com/Ascend/msmodelslim/pull/239) |
| 9 | 多模态模型量化扩展 | 支持多模态理解模型量化接入，并覆盖 Qwen2.5-Omni、Qwen3-Omni、Qwen3-VL 等模型。 | [#147](https://gitcode.com/Ascend/msmodelslim/pull/147)、[#131](https://gitcode.com/Ascend/msmodelslim/pull/131)、[#91](https://gitcode.com/Ascend/msmodelslim/pull/91) |
| 10 | GLM/Qwen/DeepSeek系列适配扩展 | 持续补齐 GLM-4.7、GLM-5、Qwen3-Coder、Qwen3.5、DeepSeek-V3.2 等模型量化支持。 | [#137](https://gitcode.com/Ascend/msmodelslim/pull/137)、[#125](https://gitcode.com/Ascend/msmodelslim/pull/125)、[#58](https://gitcode.com/Ascend/msmodelslim/pull/58)、[#136](https://gitcode.com/Ascend/msmodelslim/pull/136)、[#238](https://gitcode.com/Ascend/msmodelslim/pull/238) |
| 11 | FP4权重打包能力 | 增加 `pack fp4 to uint8` 能力，帮助用户在模型交付与部署前进行更高效的权重封装。 | [#313](https://gitcode.com/Ascend/msmodelslim/pull/313) |

## 4. 变更说明

| 序号 | 变更内容 | 变更影响 | 关联Issue/PR |
| ---- | ---- | ---- | ---- |
| 1 | 移除重复且未经验证的 Qwen3 W8A8 配置（含 `pd_mix` 相关项） | 配置来源更单一，降低误用风险；若用户使用旧配置文件，需同步替换为最新推荐配置。 | [#365](https://gitcode.com/Ascend/msmodelslim/pull/365)、[#366](https://gitcode.com/Ascend/msmodelslim/pull/366)、[#176](https://gitcode.com/Ascend/msmodelslim/issues/176) |
| 2 | 文档链接与托管路径规范化（相对路径、错误链接修复） | 用户查阅资料时的跳转成功率与定位效率提升。 | [#341](https://gitcode.com/Ascend/msmodelslim/pull/341)、[#342](https://gitcode.com/Ascend/msmodelslim/pull/342)、[#166](https://gitcode.com/Ascend/msmodelslim/issues/166) |
| 3 | 敏感层分析相关指标与文档说明完善 | 用户在敏感层分析结果解读和参数选择时更清晰，减少试错成本。 | [#359](https://gitcode.com/Ascend/msmodelslim/pull/359) |
| 4 | V1 权重描述文件中 `model_quant_type` 优先级调整（`W8A8_DYNAMIC` 高于 `W8A8`） | 输出描述信息与真实策略更一致，便于用户准确识别量化方式。 | [#187](https://gitcode.com/Ascend/msmodelslim/pull/187) |

## 5. 修复缺陷

| 序号 | Issue/Pr链接 | 问题描述 | 影响范围 |
| ---- | ---- | ---- | ---- |
| 1 | [#176](https://gitcode.com/Ascend/msmodelslim/issues/176) | 修复 Qwen3 最佳实践 YAML 中重复 W8A8 配置且包含未经验证 `pd_mix` 项的问题。 | 使用 Qwen3 最佳实践模板的量化用户 |
| 2 | [#163](https://gitcode.com/Ascend/msmodelslim/issues/163) | 修复 Qwen3.5-27B 量化报错相关问题，并配套资料改进。 | 使用 Qwen3.5-27B 量化流程的用户 |
| 3 | [#154](https://gitcode.com/Ascend/msmodelslim/pull/154) | 修复只保存 visual depth 数目 c8 权重的问题。 | 使用视觉分支相关量化场景的用户 |
| 4 | [#180](https://gitcode.com/Ascend/msmodelslim/issues/180) | 修复 GLM-5 权重量化保存后处理报错问题（含不开启 QuaRot 场景）。 | 使用 GLM-5 量化与导出流程的用户 |

## 6. 废弃与移除

不涉及。

## 7. 安全修复

不涉及。

## 8. 已知问题

| 序号 | Issue链接 | 问题描述 | 影响 | 规避措施 | 计划修复版本 |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | [#103](https://gitcode.com/Ascend/msmodelslim/issues/103) | Qwen3.5-27B 一键量化后，W8A8 模型在 vLLM 启动场景存在异常。 | 影响对应模型服务化拉起 | 建议临时采用已验证模型版本/量化配置组合，或回退到上一已验证配置模板。 | v26.0.x（待确认） |
| 2 | [#151](https://gitcode.com/Ascend/msmodelslim/pull/151) | 在特定场景下，`accelerate` 作为多卡依赖库可能导致安装失败。 | 影响部分多卡环境初始化 | 按 FAQ 中已验证方案调整环境或依赖版本。 | 持续优化中 |

## 9. 升级指引

### 9.1 升级路径

支持从 `26.0.0-alpha.1`、`26.0.0.alpha02`、`26.0.0.beta.1` 升级至 `26.0.0`。

### 9.2 升级步骤

1. 备份旧版本量化配置与自定义 YAML（尤其是 Qwen3 相关模板）。
2. 升级 msModelSlim 到 `26.0.0` 对应版本，并同步更新文档引用到 `26.0.0` 分支资料。
3. 重新执行关键模型量化与推理冒烟验证，确认输出与性能满足预期。
4. 若使用历史 Qwen3 W8A8 配置，按第 4 节 序号 1 说明替换为当前推荐配置后再执行量化。

### 9.3 不兼容变更汇总

不涉及。

## 10. 获取方式

**源码获取**

仓库地址：https://gitcode.com/Ascend/msmodelslim

Tag：26.0.0（请以最终发布 Tag 为准）

**安装方式**

`pip install msmodelslim==26.0.0`

## 11. 致谢

感谢贡献者对本版本的贡献

| 序号 | 贡献者 | 贡献内容 | 关联PR |
| ---- | ---- | ---- | ---- |
| 1 | @yangshuai | Qwen3.5-4B 适配W8A8量化与tie_word_embeddings支持 | [#265](https://gitcode.com/Ascend/msmodelslim/pull/265) |
| 2 | @hwyang | Optimized MXFP4 quantization | [#239](https://gitcode.com/Ascend/msmodelslim/pull/239) |
| 3 | @Asher Zhang | Optimized MXFP4 quantization | [#238](https://gitcode.com/Ascend/msmodelslim/pull/238) |
| 3 | @Asher Zhang | Optimized MXFP4 quantization | [#238](https://gitcode.com/Ascend/msmodelslim/pull/238) |