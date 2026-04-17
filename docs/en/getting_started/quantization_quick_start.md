# Quantization Quick Start

## Overview

msModelSlim provides two quantization modes: **one-click quantization (V1)** and **traditional quantization (V0)**.

- **One-click quantization (V1)**: This mode is designed for users with no experience in quantization. It allows users to quickly complete quantization using commands, featuring out-of-the-box usability. The system automatically matches the best practice configuration, and users only need to specify necessary parameters. In addition, users can customize refined hybrid quantization policies, which is highly flexible.
- **Traditional quantization (V0)**: This mode executes quantization using Python scripts. It is less generalized and readable than one-click quantization and has stopped evolving. It is usually used for models that are not supported by one-click quantization.

The following uses Qwen2.5-7B-Instruct as an example to describe how to complete quantization and perform inference based on vllm-ascend.

## Environment Setup

### 1. Image Preparation

vllm-ascend provides a Docker image for deployment. You can pull the pre-built image from the image repository [ascend/vllm-ascend](https://quay.io/repository/ascend/vllm-ascend?tab=tags). For details, see https://docs.vllm.ai/projects/ascend/en/latest/.

### 2. Installing msModelSlim in the image

```shell
# 1. git clone msmodelslim code
git clone https://gitcode.com/Ascend/msmodelslim.git

# 2. Go to the msmodelslim directory and run the installation script.
cd msmodelslim
bash install.sh
```

**Note**: When using the msmodelslim command line tool, do not run the msmodelslim command in the msmodelslim source code directory. Otherwise, the source code path may conflict with the installation path when the Python module is imported, causing an error during command execution.

### 3. Downloading the original floating-point weights of the foundation model

Take Qwen2.5-7B-Instruct as an example. You can obtain the original model weights from [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).

### 4. Installing other dependencies (model-related, see the Hugging Face model card)

```shell
pip install transformers==4.43.1
```

### 5. Preparing calibration data

In traditional quantization mode, a calibration data file (`.jsonl` format) is required for calibration during quantization. The example data files are stored in the `example/common/` directory, such as `boolq.jsonl` and `teacher_qualification.jsonl`.

## Quantization Mode Selection

### Method 1: One-click quantization (recommended)

One-click quantization is started using commands. The system automatically matches the best practice configuration.

#### Syntax

```bash
msmodelslim quant [ARGS]
```

#### Parameters

| Parameter| Description| Optional/Required| Description|
|---------|------|---------|------|
| `model_path` | Model path| Yes| Path to the original floating-point model weights|
| `save_path` | Path to save quantized weights| Yes| Directory for storing quantized weights|
| `device` | Quantization device| No| The default value is `"npu"` (single device). The supported values are `'npu'`, `'npu:0,1,2,3'` (multiple devices), and `'cpu'`. When multiple devices are specified, the system starts DP-based layer-wise quantization.|
| `model_type` | Model | Yes| The value is case sensitive. For details, see the [Foundation Model Support Matrix](../model_support/foundation_model_support_matrix.md).|
| `quant_type` | Quantization Type| Either `config_path` or this parameter is required.| The supported values are `w4a8`, `w4a8c8`, `w8a8`, `w8a8s`, `w8a8c8` and `w16a16s`. For details, see [Foundation Model Support Matrix](../model_support/foundation_model_support_matrix.md).|
| `config_path` | Specifies the configuration path.| Either `quant_type` or `quant_type`| The configuration file is in YAML format. Currently, only the configurations verified in the best practice library are supported.|
| `trust_remote_code` | Whether to trust the custom code| No| Default value: `False`. If this parameter is set to `True`, the code file in the floating-point model weight may be executed. Ensure that the floating-point model source is secure and reliable.|

**NOTE**
- The configuration files in the best practice library are stored in `msmodelslim/lab_practice`.
- If the optimal configuration is not found in the best practice library, the system asks you whether to use the default configuration, that is, to use `msmodelslim/lab_practice/default/default.yaml` for quantization.
- To print quantization run logs, you can set the environment variable `MSMODELSLIM_LOG_LEVEL` to `INFO` (default) or `DEBUG`.

#### Example

Use the one-click quantization function to quantize the Qwen2.5-7B-Instruct model in w8a8 mode.

```bash
msmodelslim quant --model_path ${MODEL_PATH} --save_path ${SAVE_PATH} --device npu:0,1 --model_type Qwen2.5-7B-Instruct --quant_type w8a8 --trust_remote_code True
```

Note that:
- `${MODEL_PATH}` indicates the path of the original floating-point weights of Qwen2.5-7B-Instruct.
- `${SAVE_PATH}` indicates the user-defined path for saving the quantized weights.

### Method 2: Traditional Quantization (Using Python Scripts)

Traditional quantization is performed using Python scripts.

#### Syntax

Different models have their own quantization scripts. The following uses the Qwen model as an example:

```bash
python3 example/Qwen/quant_qwen.py [ARGS]
```

#### Parameter description

| Parameter| Description| Optional| Description|
|---------|------|---------|------|
| `model_path` | Model path| Yes| Path of the original floating-point model weights|
| `save_directory` | Path for saving quantized weights| Yes| Directory for saving the quantized weights|
| `calib_file` | Calibration data file| No| Path of the calibration data file (`.jsonl` format). By default, `example/common/teacher_qualification.jsonl` is used.|
| `w_bit` | Number of requantization bits| No| Default value: **8** In the quantization scenario of foundation models, this parameter can be set to 8 or 16. In the sparse quantization scenario, this parameter must be set to 4.|
| `a_bit` | Number of quantization bits for activation values| No| Default value: **8** In the quantization scenario of foundation models, this parameter can be set to 8 or 16. In the sparse quantization scenario, this parameter must be set to 8.|
| `device_type` | Device type| No| Default value: `cpu`. The value can be `cpu` or `npu`.|
| `act_method` | Quantization method for activation| No| Default value: **1**. 1: min-max quantization; 2: histogram quantization; 3: automatic mixed precision quantization (recommended)|
| `anti_method` | Outlier suppression method| No| The value can be `m1` (SmoothQuant), `m2` (enhanced SmoothQuant), `m3` (AWQ), `m4` (smooth optimization), `m5` (CBQ), or `m6` (Flex smooth).|
| `model_type` | Model Type| No| For the Qwen model, the value can be `qwen1`, `qwen1.5`, `qwen2`, `qwen2.5` or `qwen3`. The default value is `qwen2`.|
| `trust_remote_code` | Whether to trust custom code| No| Default value: `False`|

**More parameters:** Traditional quantization supports more advanced parameters, such as `disable_names` (quantized layers that are manually rolled back), `fraction` (proportion of abnormal values in sparse quantization), and `use_kvcache_quant` (KV cache quantization). For details about the parameters, see the README.md file in the directory of each model.

#### Example

**Example 1: Qwen2.5-7B-Instruct W8A8 quantization**

```bash
cd msmodelslim
python3 example/Qwen/quant_qwen.py \
    --model_path ${MODEL_PATH} \
    --save_directory ${SAVE_PATH} \
    --calib_file example/common/boolq.jsonl \
    --w_bit 8 \
    --a_bit 8 \
    --device_type npu \
    --trust_remote_code True
```

**NOTE**
- The quantization scripts of different models are stored in the corresponding model subdirectories in the `example/` directory, such as `example/Qwen/quant_qwen.py` and `example/Llama/quant_llama.py`.
- For details about the quantization parameters and best practices of each model, see the README.md file in the corresponding model directory.
- To use multi-device quantization on the NPU, configure the following environment variable first:
  ```shell
  export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
  ```

## Quantization result output

After the quantization is complete, the following files are generated in the save path:

```yaml
├── config.json # Original model configuration file
├── generation_config.json # Original generation configuration file 
├── quant_model_description.json # Quantization weight description file
├── quant_model_weight_w8a8.safetensors # quantization weight file
├── tokenizer_config.json # Original tokenizer configuration file
├── tokenizer.json # Original tokenizer vocabulary
└── vocab.json # Original vocabulary mapping file (for some models)
```

**File description:**
- `quant_model_description.json` (or `quant_model_description_{quant_type}.json`) - Contains quantization parameters and configuration information, and describes the quantization type (W8A8, FLOAT, etc.) of each weight.
- `quant_model_weight_{quant_type}.safetensors` - Actual quantized model weight file
- Other files are the configuration and vocabulary files required for model inference, which are obtained from the original floating-point directory.

## Using the Quantized Weights

After quantization is complete, you can use the generated quantized weights for inference. The usage method varies depending on the inference framework:

### 1. Using in vllm-ascend

You can run the Docker container by referring to the official vllm-ascend document (Qwen3-32B-W4A4 Tutorial) (https://docs.vllm.ai/projects/ascend/en/latest/tutorials/Qwen3-32B-W4A4.html).

#### 1.1 Environment Preparation and Model Directory Structure

Assume that you have completed W8A8 quantization of Qwen2.5-7B-Instruct using msModelSlim. The path for saving the quantized weights is as follows:

```bash
SAVE_PATH=/home/models/Qwen2.5-7B-w8a8
```

#### 1.2 Single-Device Online Service Deployment

To provide an online service on the Ascend device using vllm-ascend, run the following command:

```bash
vllm serve /home/models/Qwen2.5-7B-w8a8 \
  --served-model-name "Qwen2.5-7B-w8a8" \
  --max-model-len 4096 \
  --quantization ascend
```

Note:

- The `model` path `/home/models/Qwen2.5-7B-w8a8` is the directory of the quantized model output by msModelSlim.
- `--quantization ascend`: specifies the quantized inference backend that adapts to Ascend and loads the weights generated by msModelSlim.
- Other parameters (such as `--max-model-len`) can be adjusted based on the actual service scenario.

After the service is started, you can send an inference request through the HTTP API. For example:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "Qwen2.5-7B-w8a8",
        "prompt": "what is large language model?",
        "max_tokens": 128,
        "top_p": 0.95,
        "top_k": 40,
        "temperature": 0.0
      }'
```

Note that:

- The `model` field must be the same as the value of `--served-model-name`.
- During inference, you only need to specify the directory of the quantized model, and do not need to transfer the original floating-point weights.

#### 1.3 Single-device offline inference (Python API)

If you want to directly load the quantized model in the Python script for offline inference, you can use the `LLM` API of vllm-ascend.

```python
from vllm import LLM, SamplingParams

prompts = [
    "Hello, my name is",
    "The future of AI is",
]

sampling_params = SamplingParams(
    temperature=0.6,
    top_p=0.95,
    top_k=40,
)

llm = LLM(
    model="/home/models/Qwen2.5-7B-w8a8", # msModelSlim quantization output directory
    max_model_len=4096,
    quantization="ascend", # Enable Ascend quantization inference.
)

outputs = llm.generate(prompts, sampling_params)
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

Key points:

- `model` still points to the directory where the quantized weights are stored.
- `quantization="ascend"` must be explicitly set to enable the Ascend quantization inference path.
- Other sampling parameters can be adjusted based on the service requirements.

## Other

### Supported models and quantization types

You can check the support status of different models in the [foundation model support matrix](../model_support/foundation_model_support_matrix.md).
- Models marked with `One-Click Quantization` support one-click quantization.
- All models with quantization scripts in the `example/` directory support traditional quantization.

### Quantization suggestions for foundation models

For very large models (7B or larger), if the GPU memory is insufficient, you can try the following methods:
1. **Layer-wise quantization**: This is enabled by default in one-click quantization. (For details, see../feature_guide/quick_quantization_v1/usage.md#Layer-wise quantization and distributed layer-wise quantization.) It is not supported in traditional quantization.
2. **Quantization on the CPU**: Set `--device cpu` (one-click quantization) or `--device_type cpu` (traditional quantization). This method is slower but requires less GPU memory.

### Supported quantization algorithms

For details about the algorithms supported by one-click quantization, see [Algorithms Supported by One-Click Quantization V1](../introduction/README.md).

### FAQs

**Q: What should I do if the GPU memory is insufficient during quantization?**

A: You can try the following methods:
1. Use layer-wise quantization, which takes effect by default in one-click quantization and is not supported in traditional quantization.
2. Use the CPU for quantization (`--device cpu` or `--device_type cpu`). This method is slow but requires less GPU memory.

**Q: What should I do if the accuracy of the quantized model decreases significantly?**

A: You can try the following methods:
1. Use a higher-precision quantization type (for example, from w4a8 to w8a8).
2. Refer to the best practice configuration of the model in the `msmodelslim/lab_practice` directory.
3. Check whether the outlier suppression algorithm, quantization strategy, and calibration dataset are appropriate. For details, see [Quantization Accuracy Tuning Guide](../case_studies/quantization_precision_tuning_guide.md).

**Q: How can I verify the quantization effect?**

A: You can use the inference framework to perform online or offline inference, compare the output differences before and after quantization with the same input, and compare the differences in the [dataset scores](https://ais-bench-benchmark.readthedocs.io/zh-cn/latest/base_tutorials/all_params/datasets.html#id3) before and after quantization.

**Q: How do I select a quantization mode?**

A: The suggestions for selecting a quantization mode are as follows:
- If the model supports one-click quantization, you are advised to use one-click quantization.
- If the model does not support one-click quantization, you are advised to use traditional quantization (which has stopped evolving).

**Q: What are the differences between the weight files generated by one-click quantization and traditional quantization?**

A: The weight files generated by the two methods are in the same format and can both be used for inference. Major differences are as follows:
- One-click quantization uses the best practice configuration, which may contain some optimizations.
- Traditional quantization supports the exclusive format of the MindIE inference framework, which can be used for compatibility with earlier versions. One-click quantization supports the AscendV1 format (for more information about this format, see the description in AscendV1Config), which can be used for multiple frameworks (MindIE, vllm-ascend, and SGLang).
