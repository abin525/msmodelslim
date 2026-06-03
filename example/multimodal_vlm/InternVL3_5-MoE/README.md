# InternVL 3.5 MoE 量化说明

## 模型介绍

- [InternVL 3.5](https://huggingface.co/OpenGVLab/InternVL3_5-241B-A28B) 是由上海人工智能实验室推出的多模态大模型书生·万象系列的最新版本。InternVL 3.5 通过级联强化学习（Cascade RL）、视觉分辨率路由器（ViR）与解耦视觉语言部署（DvD）等创新，显著提升了推理能力、部署效率与通用能力。其中 InternVL3.5-241B-A28B 采用稀疏 MoE 架构，总参数量 241B，激活参数量 28B，在开源多模态大模型中取得了领先的通用多模态、推理、文本和智能任务成绩。

## 使用前准备

- 安装 msModelSlim 工具，详情请参见[《msModelSlim工具安装指南》](../../../docs/zh/getting_started/install_guide.md)。

- 需安装依赖包：

  ```bash
  pip install timm
  ```

## InternVL 3.5 MoE 模型当前已验证的量化方法

| 模型 | 原始浮点权重 | 量化方式 | 推理框架支持情况 | 量化命令 |
|------|-------------|---------|----------------|---------|
| InternVL3_5-241B-A28B | [InternVL3_5-241B-A28B](https://huggingface.co/OpenGVLab/InternVL3_5-241B-A28B) | W8A8 混合量化 | vLLM Ascend | [W8A8 混合量化](#internvl3_5-241b-a28b-w8a8混合量化) |

**说明：**

- 点击量化命令列中的链接可跳转到对应的具体量化命令。
- W8A8 混合量化：Attention 和常规 MLP 层使用静态量化，MoE experts 使用动态量化。

## 量化特性

### MoE 专家层自动转换

- **3D 权重拆分**: 自动将融合的 3D 专家权重拆分为独立的 `nn.Linear` 层
- **逐层处理**: 结合 v1 框架的逐层加载机制，在加载每一层时自动完成 MoE 转换
- **内存友好**: 转换过程采用 in-place 策略，及时释放原始 3D 权重，大幅降低内存占用

### 混合量化策略

- **Attention 层**: W8A8 静态量化（激活 per_tensor），适合激活分布稳定的层
- **MoE Experts**: W8A8 动态量化（激活 per_token），适应不同 token 的激活差异，保持精度
- **语言部分 MLP Gate 层**: 不进行量化，保持浮点精度，确保专家路由准确性
- **视觉部分 linear_fc2 层**: 精度敏感，不进行量化，保持浮点精度

### 逐层量化

- **内存优化**: 支持逐层加载、量化、offload 的流程，显著降低显存占用
- **单卡支持**: 结合逐层量化特性，可在 Atlas 800I A2 (64G) 设备上完成大模型量化

## 使用示例

### <span id="internvl3_5-241b-a28b-w8a8混合量化">InternVL3_5-241B-A28B W8A8 混合量化</span>

该模型的量化已集成至[一键量化](../../../docs/zh/feature_guide/quick_quantization_v1/usage.md#参数说明)。

```shell
msmodelslim quant \
    --model_path {model_path} \
    --save_path {save_path} \
    --device npu \
    --model_type InternVL3_5-241B-A28B \
    --quant_type w8a8 \
    --trust_remote_code True
```

## 附录

### 相关资源

- [一键量化配置协议说明](../../../docs/zh/feature_guide/quick_quantization_v1/usage.md#量化配置协议详解)
- [multimodal_vlm_modelslim_v1 量化服务配置详解](../../../docs/zh/feature_guide/quick_quantization_v1/usage.md#multimodal_vlm_modelslim_v1-配置详解)
- [逐层量化特性说明](../../../docs/zh/feature_guide/quick_quantization_v1/usage.md#逐层量化及分布式逐层量化)
