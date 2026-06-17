<h1 align="center"> MindStudio ModelSlim</h1>

<div align="center">
  <br />
  <br />
  <img src="docs/assets/modelslim_slogan.png" alt="ModelSlim Slogan" width="340" />
  <p align="center">
    <em>Simple, fast, and lean—msModelSlim is all you need.</em>
  </p>
  <strong>昇腾模型压缩工具</strong>
  <!-- 用分隔线替代背景 -->

 [![快速入门](https://badgen.net/badge/快速入门/QuickStart/blue)](docs/zh/quick_start/msmodelslim_quick_start.md)
 [![AI问答(DeepWiki)](https://badgen.net/badge/AI问答/DeepWiki/blue)](https://deepwiki.com/Keithwwa/msmodelslim) 
 [![AI问答(ZRead)](https://badgen.net/badge/AI问答/ZRead/blue)](https://zread.ai/mindstudio-docs/master) 
 [![精确搜索](https://badgen.net/badge/精确搜索/ReadTheDocs/blue)](https://msmodelslim.readthedocs.io/zh-cn/latest/) 
 [![昇腾社区](https://badgen.net/badge/昇腾社区/Community/blue)](https://www.hiascend.com/cn/developer/software/mindstudio) 
 [![报告问题](https://badgen.net/badge/报告问题/Issues/blue)](https://gitcode.com/Ascend/msmodelslim/issues/new) 

</div>

## ✨ 最新消息

<span style="font-size:14px;">

🔹 **[2026.06.01]**：支持 InternVL3_5-38B W8A8 、InternVL3_5-241B-A28B W8A8 、 Kimi-K2.6 W4A8 量化  
🔹 **[2025.04.01]**：支持 DeepSeek-V4-Flash W8A8 、 Kimi-K2.5 W4A8 量化  
🔹 **[2025.03.01]**：支持 GLM-4.6V W8A8 量化  

</span>

<details>
<summary>📋 历史更新（点击展开）</summary>

### 🗓️ 2026年2月

- msModelSlim 支持 Qwen3-Omni-30B-A3B-Thinking、Qwen3-Omni-30B-A3B-Instruct W8A8量化
- msModelSlim 支持 Qwen2.5-Omni-7B W8A8 量化
- msModelSlim 支持 Qwen3.5-397B-A17B W8A8 量化
- msModelSlim 支持 GLM-5 W4A8 量化
- msModelSlim 优化一键量化场景推荐

### 🗓️ 2026年1月

- msModelSlim 支持 Qwen3-VL-32B-Instruct W8A8 量化

### 🗓️ 2025年12月

- msModelSlim 支持量化精度反馈自动调优，可根据精度需求自动搜索最优量化配置
- msModelSlim 支持自主量化多模态理解模型，支持多模态理解模型的量化接入
- msModelSlim 一键量化支持多卡量化，支持分布式逐层量化，提升大模型量化效率
- msModelSlim 支持 DeepSeek-V3.2 W8A8 量化，单卡64G显存、100G内存即可执行
- msModelSlim 支持 DeepSeek-V3.2-Exp W4A8 量化，单卡64G显存、100G内存即可执行
- msModelSlim 支持 Qwen3-VL-235B-A22B W8A8 量化

### 🗓️ 2025年11月

- msModelSlim 模型适配支持插件化和配置注册，支持依赖预检

### 🗓️ 2025年10月

- msModelSlim 支持 Qwen3-235B-A22B W4A8、Qwen3-30B-A3B W4A8 量化。vLLM Ascend已支持量化模型推理部署 部署指导

### 🗓️ 2025年9月

- msModelSlim 支持 DeepSeek-V3.2-Exp W8A8 量化，单卡64G显存，100G内存即可执行
- msModelSlim 现已解决Qwen3-235B-A22B在W8A8量化下频繁出现"游戏副本"等异常token的问题 Qwen3-MoE 量化推荐实践
- msModelSlim 支持DeepSeek R1 W4A8 per-channel 量化【Prototype】
- msModelSlim 支持大模型量化敏感层分析

### 🗓️ 2025年8月

- msModelSlim 支持 Wan2.1 模型一键量化
- msModelSlim 支持大模型逐层量化，显著降低大模型量化内存占用
- msModelSlim 支持大模型 SSZ 权重量化算法，通过迭代搜索最优缩放因子和偏移量提升量化精度

</details>

> 注： **Prototype**特性未经过充分验证，可能存在不稳定和bug问题，**beta**表示非商用特性

## 📖 简介

MindStudio ModelSlim（昇腾模型压缩工具，msModelSlim），一个以加速为目标、压缩为技术、昇腾为根本的亲和压缩工具。包含量化和压缩等一系列推理优化技术，旨在加速大语言稠密模型、MoE模型、多模态理解模型、多模态生成模型等。

昇腾AI模型开发用户可以灵活调用Python API接口，适配算法和模型，完成精度性能调优，并支持导出不同格式模型，通过MindIE、vLLM Ascend等推理框架在昇腾AI处理器上运行。


## ⚙️ 功能介绍
### 🧩 模型支持矩阵

模型支持矩阵旨在以表格形式呈现不同功能和模型已适配场景的情况。

具体模型支持矩阵请查看《[模型支持矩阵](./docs/zh/model_support/foundation_model_support_matrix.md)》。

### 📘 功能指南

功能指南基于msModelSlim不同架构下的功能支持情况，提供功能介绍和使用说明。

具体功能指南请查看《[工具文档](./docs/zh/feature_guide/quick_quantization_v1/usage.md)》，在左侧导航栏选择查看具体功能介绍。

### ⚙️ 自主量化

面向需要将自有模型接入 msModelSlim 的开发者，提供自主将模型接入msModelSlim一键量化的指导。

建议先阅读《[架构说明](./docs/zh/developer_guide/architecture.md)》了解整体设计，再查看《[LLM大模型接入指南](./docs/zh/developer_guide/integrating_models.md)》以及《[多模态理解模型接入指南](./docs/zh/developer_guide/integrating_multimodal_understanding_model.md)》完成模型接入。

## 🚀 快速入门

帮助用户快速通过一键量化的方式完成大模型量化功能，具体请查看《[量化快速入门](./docs/zh/getting_started/quantization_quick_start.md)》。

## 📦 安装指南

具体安装步骤请查看《[《msModelSlim工具安装指南](./docs/zh/getting_started/install_guide.md)》。

## 📘 使用指南


## 💡 典型案例

| 案例分类                 | 案例名称                                                                 |
|--------------------------|--------------------------------------------------------------------------|
| v1框架量化精度调优       | [v1框架量化精度调优指南](./docs/zh/case_studies/quantization_precision_tuning_guide.md) |
| v1框架Qwen3-32B 精度调优 | [v1框架Qwen3-32B w8a8精度调优案例](./docs/zh/case_studies/qwen3_32b_w8a8_precision_tuning_case.md) |
| **权重转换**             | [msModelSlim量化权重转AutoAWQ&AutoGPTQ使用指南](./docs/zh/case_studies/msmodelslim_quantized_weight_to_autoawq_autogptq.md) |
| **推理部署**             | [加速库&MindIE-Torch场景下的量化权重使用案例](./docs/zh/case_studies/quantization_weight_use_cases_in_acceleration_and_mindie_torch.md) |


## ❓ FAQ

相关FAQ请参考《[FAQ](./docs/zh/appendix/faq.md)》。

## 🌌 智能检索

为提升文档查阅效率，我们提供多种高效检索方式：  
🔹 [AI 问答（DeepWiki）](https://deepwiki.com/Keithwwa/msmodelslim)：自然语言问答，快速把握项目架构与模块关系。   
🔹 [AI 问答（ZRead）](https://zread.ai/mindstudio-docs/master)：中文问答体验更优，精准定位功能用法与细节。   
🔹 [精确搜索（ReadTheDocs）](https://msmodelslim.readthedocs.io/zh-cn/latest/)：关键词全文检索，直达接口、参数与报错等信息。  


## 🛠️ 贡献指南

请参考《[贡献指南](./docs/zh/appendix/CONTRIBUTING.md)》

## ⚖️ 相关说明

🔹 《[版本说明](docs/zh/release_notes/release_notes.md)》  
🔹 《[许可证声明](docs/zh/legal/license_notice.md)》  
🔹 《[安全声明](docs/zh/legal/security_statement.md)》  
🔹 《[免责声明](docs/zh/legal/disclaimer.md)》  

## 🤝 建议与交流

欢迎大家为社区做贡献。如果有任何疑问或建议，请提交[Issues](https://gitcode.com/Ascend/msmodelslim/issues)，我们会尽快回复。感谢您的支持。

|                                                                            即时互动（微信群）                                                                             |                                                                                  官方资讯（公众号）                                                                                   | 深度支持（助手/论坛）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
|:------------------------------------------------------------------------------------------------------------------------------------------------------------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| <img src="https://raw.gitcode.com/mengguangxin/docs/files/dev_0526/common/Writing_Template/figures/qr_code_wechat_work.png" width="120"><br><sub>*扫码加入技术交流群*</sub> | <img src="https://raw.gitcode.com/mengguangxin/docs/files/dev_0526/common/Writing_Template/figures/qr_code_wechat_official_account.png" width="120"><br><sub>*扫码关注官方公众号*</sub> | 扫码入群并关注公众号，直达 MindStudio 用户与开发者最快捷的交流平台：<br> **快速提问：** 与社区小伙伴即时探讨技术问题<br>**掌握动态：** 第一时间获取版本发布与功能更新通知<br> **经验共享：** 与广大开发者交流最佳实践与实战心得  <br> <br> **更多支持渠道**：👉 昇腾助手：[![WeChat](https://img.shields.io/badge/WeChat-07C160?style=flat-square&logo=wechat&logoColor=white)](https://gitcode.com/Ascend/msit/blob/master/docs/zh/figures/readme/xiaozhushou.png) 👉 昇腾论坛：[![Website](https://img.shields.io/badge/Website-%231e37ff?style=flat-square&logo=RSS&logoColor=white)](https://www.hiascend.com/forum/) |

## 🙏 致谢

本工具由华为公司的下列部门联合贡献：
🔹 昇腾计算MindStudio开发部
🔹 计算产品线
🔹 华为云昇腾云服务
🔹 2012实验室
感谢来自社区的每一个 PR，欢迎贡献！