# Kimi 量化案例

## 模型介绍

- [Kimi-K2-Instruct](https://huggingface.co/moonshotai/Kimi-K2-Instruct)是Moonshot AI推出的高性能大语言模型，专为高效执行复杂指令而设计。该模型基于Kimi Chat核心技术优化，提升了响应速度、准确性和稳定性，尤其在长文本处理和多轮对话中表良好。其核心功能包括多语言处理（中英双语）、文件上传（PDF、Word等）及实时联网搜索，适用于文档分析、代码生成和创意写作等任务。此外，模型具备强大的数学计算和逻辑推理能力，能精准处理学术研究、商业分析等场景。通过持续迭代和用户反馈优化，Kimi-K2-Instruct不断进化，为用户提供更智能、可靠的AI助手体验。

- [Kimi-K2-Instruct-0905](https://huggingface.co/moonshotai/Kimi-K2-Instruct-0905)是月之暗面（Moonshot AI）开发的高效指令遵循语言模型。它基于Kimi Chat 1.0架构优化，专注于准确理解和执行复杂的人类指令。该模型在代码生成、多轮对话、逻辑推理及中文处理方面表现突出，具备强大的上下文处理能力。其设计注重响应质量与实用性，适合作为智能助手、内容创作及开发者工具等多种场景下的核心AI引擎。

- [Kimi-K2-Thinking](https://huggingface.co/moonshotai/Kimi-K2-Thinking)是Moonshot AI推出的深度推理增强版大语言模型，专为复杂逻辑任务设计。基于Kimi-K2-Instruct优化，它强化了数学计算、多步推理和问题分解能力，在学术研究、商业分析等场景表现良好。模型支持长上下文（约200万字），准确理解多轮对话和长文档，并具备多语言处理能力。通过持续迭代，它在代码生成、创意写作等任务中提供更精准的解决方案，成为高效智能助手。

## 环境配置

- 环境配置请参考[安装指南](../../docs/安装指南.md)。
- 对于Kimi系列模型，由于模型比较大，请先完成"运行前必检"（[Kimi运行前必检](#运行前必检)）。
- 由于模型量化（Model Quantization）对显存要求较高，请确保在单卡显存不低于64G的环境下执行。

## 支持的模型版本与量化策略

| 模型系列                  | 模型版本              | HuggingFace链接                                              | W8A8 | W8A16 | W4A8 | W8A8C8 | W4A8C8 | 稀疏量化 | KV Cache | Attention | FA3量化 | MTP量化 | 量化命令                                |
| ------------------------- | --------------------- | ------------------------------------------------------------ | ---- | ----- | ---- | ------ | ------ | -------- | -------- | --------- | ------- | ------- | --------------------------------------- |
| **Kimi K2-Instruct** | Kimi-K2-Instruct | [Kimi-K2-Instruct](https://huggingface.co/moonshotai/Kimi-K2-Instruct) | ✅    |       |   ✅   |        |        |          |          |           |         |         | [W8A8](#Kimi-K2-Instruct-w8a8量化) / [W4A8](#Kimi-K2-Instruct-w4a8量化)|
| **Kimi K2-Instruct-0905** | Kimi-K2-Instruct-0905 | [Kimi-K2-Instruct-0905](https://huggingface.co/moonshotai/Kimi-K2-Instruct-0905) | ✅    |       |   ✅   |        |        |          |          |           |         |         | [W8A8](#Kimi-K2-Instruct-0905-w8a8量化) / [W4A8](#Kimi-K2-Instruct-0905-w4a8量化)|
| **Kimi K2-Thinking** | Kimi-K2-Thinking | [Kimi-K2-Thinking](https://huggingface.co/moonshotai/Kimi-K2-Thinking) | ✅    |       |      |        |        |          |          |           |         |         | [W8A8](#Kimi-K2-Thinking-w8a8量化) |

**说明：**

- ✅ 表示该量化策略已通过msModelSlim官方验证，功能完整、性能稳定，建议优先采用。
- 空格表示该量化策略暂未通过msModelSlim官方验证，用户可根据实际需求进行配置尝试，但量化效果和功能稳定性无法得到官方保证。
- 点击量化命令列中的链接可跳转到对应的具体量化命令。

## 量化权重生成

### 使用案例

请将`${model_path}`和`${save_path}`替换为用户实际路径。

#### 运行前必检

Kimi-K2系列模型较大，且存在需要手动适配的点，为了避免浪费时间，在运行脚本前，请根据以下必检项对相关内容进行更改。

1、昇腾（Ascend）不支持flash_attn库，运行时需要注释掉权重文件夹中modeling_deepseek.py中的部分代码

![img.png](img.png)

2、需安装4.48.2版本的transformers

3、当前transformers不支持FP8量化格式加载，需要将权重文件夹中config.json中的以下字段删除：

![img_1.png](img_1.png)

#### Kimi-K2-Instruct系列

##### <span id="Kimi-K2-Instruct-w8a8量化">Kimi-K2-Instruct W8A8量化</span>

  ```shell
  msmodelslim quant --model_path ${model_path} --save_path ${save_path} --device npu --model_type Kimi-K2-Instruct --quant_type w8a8 --trust_remote_code True
  ```

##### <span id="Kimi-K2-Instruct-w4a8量化">Kimi-K2-Instruct W4A8量化</span>

  ```shell
  msmodelslim quant --model_path ${model_path} --save_path ${save_path} --device npu --model_type Kimi-K2-Instruct --quant_type w4a8 --trust_remote_code True
  ```

##### <span id="Kimi-K2-Instruct-0905-w8a8量化">Kimi-K2-Instruct-0905 W8A8量化</span>

  ```shell
  msmodelslim quant --model_path ${model_path} --save_path ${save_path} --device npu --model_type Kimi-K2-Instruct-0905 --quant_type w8a8 --trust_remote_code True
  ```

##### <span id="Kimi-K2-Instruct-0905-w4a8量化">Kimi-K2-Instruct-0905 W4A8量化</span>

  ```shell
  msmodelslim quant --model_path ${model_path} --save_path ${save_path} --device npu --model_type Kimi-K2-Instruct-0905 --quant_type w4a8 --trust_remote_code True
  ```

#### Kimi-K2-Thinking系列

##### <span id="Kimi-K2-Thinking-w8a8量化">Kimi-K2-Thinking W8A8量化</span>
  1、由于Kimi-K2-Thinking官方权重为W4A16格式，需要先反量化为BF16，再量化至W8A8

  2、拉取反量化脚本，执行反量化
  ```shell
  git clone https://gitcode.com/libarry/msit_9400.git
  cd msit_9400
  git checkout k2
  cd msmodelslim/example/DeepSeek
  python convert_int4_to_bf16.py \
    --input-int4-hf-path ${model_path} \
    --output-bf16-hf-path ${save_path}
  ```
  注意：反量化完成后，需要将原模型文件中除权重文件以外的其他文件拷贝到新生成的量化权重路径下

  3、拷贝完成后，运行以下命令执行W8A8量化
  ```shell
  msmodelslim quant --model_path ${model_path} --save_path ${save_path} --device npu --model_type Kimi-K2-Thinking --quant_type w8a8 --trust_remote_code True
  ```