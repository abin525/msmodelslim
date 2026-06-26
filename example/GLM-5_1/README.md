# GLM5.1-MOE 量化说明

## 模型介绍

[GLM-5.1](https://huggingface.co/zai-org/GLM-5.1)是智谱 AI 发布的开源旗舰大语言模型，定位为面向智能体工程（Agentic Engineering）的下一代旗舰模型，旨在成为能独立完成项目的自主智能体（Autonomous Agent）基座，它标志着从“工程”迈向“全自治智能体”的演进。

## 使用前准备

- 安装 msModelSlim 工具，详情请参见[《msModelSlim工具安装指南》](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/getting_started/install_guide/)。
- transformers版本需要配置安装 5.2.0 版本：

  ```bash
  pip install transformers==5.2.0
  ```

## 支持的模型版本与量化策略

| 模型系列 | 模型版本 | HuggingFace链接                                                 | W8A8(C8) | W8A16 | W4A8(C8) | W4A16 | W4A4C8(mxfp4) | 稀疏量化 | KV Cache | Attention | 量化命令                                          |
|---------|---------|---------------------------------------------------------------|-----|-----|-----|--------|------|---------|----------|-----------|-----------------------------------------------|
| **GLM5.1-MOE** | GLM-5.1 | <https://huggingface.co/zai-org/GLM-5.1> | ✅ |  | ✅ |        | ✅ |  | ✅ |   ||

**说明：**

- ✅ 表示该量化策略已通过msModelSlim官方验证，功能完整、性能稳定，建议优先采用。
- 空格表示该量化策略暂未通过msModelSlim官方验证，用户可根据实际需求进行配置尝试，但量化效果和功能稳定性无法得到官方保证。
- 点击量化命令列中的链接可跳转到对应的具体量化命令。
- 其中W8A8(C8)、W4A8(C8)支持一键量化，W4A4C8(mxfp4)不支持一键量化

## 一键量化生成量化权重

一键量化命令参考[《一键量化使用指南》](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/feature_guide/quick_quantization_v1/usage/)。

### GLM-5.1 一键量化命令示例

``` bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --model_type GLM-5.1 \
  --quant_type w8a8 \
  --trust_remote_code True
```

- 其中`MODEL_PATH`为GLM-5.1模型的路径，`SAVE_PATH`为量化后的权重保存路径。
- 该一键量化命令匹配使用的量化配置文件为[glm_5_1_w8a8.yaml](../../lab_practice/glm_5/glm_5_1_w8a8.yaml)，可以在其中查看具体的量化策略。
