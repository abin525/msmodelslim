# MindStudio ModelSlim 使用指南

<br>

## 1. 功能概述

**MindStudio ModelSlim（msModelSlim）** 是昇腾生态下的高性能模型压缩工具，支持稠密LLM、MoE及多模态模型的量化与压缩，开发者可通过Python API快速调优并导出适配MindIE、vLLM-Ascend等框架的模型，在昇腾AI处理器上高效部署。

| 功能名称 | 功能描述 |
|---------|--------|
| **一键量化** | 集成主流大模型量化最佳实践，支持 W4A8、W8A8、W8A16 等多种量化类型，自动匹配最优配置，开箱即用。 |
| **自主量化** | 提供标准接入框架，支持开发者将自有 LLM 及多模态模型快速集成至一键量化流程。 |
| **敏感层分析** | 多维度评估各层量化敏感度，精准定位应回退或提位宽的层，为量化配置调优提供数据支撑。 |
| **自动调优** | 根据精度目标自动迭代搜索量化配置，量化与评估全流程自动化，无需人工反复调参。 |
| **权重转换** | 无需校准集，离线对已有量化权重做格式与精度变换（如 FP8→BF16、BF16→MXFP8）。 |

## 2. 使用方法

### 2.1 一键量化

本功能基于 msModelSlim 在不同架构下的能力支持情况，提供相应的使用说明与操作指引。

详细使用方法请参见《[一键量化使用指南](./docs/zh/feature_guide/quick_quantization_v1/usage.md)》，您可在左侧导航栏中选择具体功能模块查看相关介绍。

### 2.2 自主量化

面向希望将自有模型接入 msModelSlim 的开发者，本节提供完整的模型集成指导。

建议您首先阅读《[架构说明](./docs/zh/developer_guide/architecture.md)》以了解整体设计逻辑，随后参考以下文档完成模型接入：  
- 《[LLM 大模型接入指南](./docs/zh/developer_guide/integrating_models.md)》  
- 《[多模态理解模型接入指南](./docs/zh/developer_guide/integrating_multimodal_understanding_model.md)》