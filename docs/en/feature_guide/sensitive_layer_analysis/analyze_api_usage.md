---
toc_depth: 3
---
# Quantization-Sensitive Layer Analysis Tool Instructions

## Overview

`analyze` is a function API of the msModelSlim tool for analyzing quantization-sensitive layers in a model. It helps users identify quantization-sensitive layers and optimize them accordingly.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide.

## Function Description

### Ascend AI Processor Support
Currently, only the Atlas A3 training products, Atlas A3 inference products, Atlas A2 training products, Atlas 800I A2 inference products, and Atlas 200I A2 Box heterogeneous components are supported. The memory size must be greater than 1.5 times the model size.


### Function

- **Multi-dimensional analysis**: Three measurement algorithms are supported: `std`, `quantile`, and `kurtosis`. The layer sensitivity can be accurately evaluated from multiple dimensions, such as data distribution, robustness, and kurtosis.
- **Flexible configuration**: The calibration dataset (in JSON or JSONL format), layer name matching, and various parameter options can be customized to meet the quantization requirements in different scenarios.
- **Intelligent output**: The list of top K sensitive layers can be printed. The actual number of printed layers may be greater than or equal to the target number. For example, the QKV layers are printed together.

### Precautions
- The transformer version depends on the model and is irrelevant to the quantization function.
- The number of rolled back layers is restricted by the implementation of the inference engine. Therefore, the number may be different from that specified by the topk parameter.
- The default value of topk is 15, which is used as an empirical value for rollback and is for reference only. If the printed layers involve qkv, qkv will be printed together.
- For security purposes, trust_remote_code is set to False by default, indicating that users do not need to take security protection measures on external inputs.
- Currently, sensitive layer analysis supports only large language models.

### Syntax

```bash
msmodelslim analyze [Parameter options]
```

### Parameters

#### Mandatory parameters

| Parameter| Type| Default Value| Description| Example Value|
|------|------|--------|------|--------|
| `--model_type` | `str` | - | Model type, which is used to specify the model architecture to be analyzed. For details, see the following parameter description.| `Qwen2.5-7B-Instruct` |
| `--model_path` | `str` | - | Path of the original model. You are advised to use an absolute path.| `/path/Qwen2.5-7B-Instruct` |

#### Option

| Parameter| Type| Default Value| Description| Example Value|
|------|------|--------|------|--------|
| `--device` | `str` | `npu` | Target device for analysis. The options are `npu` and `cpu`.| `npu` |
| `--pattern` | `List[str]` | `["*"]` | List of names of the layers to be analyzed. Wildcard matching is supported. Multiple patterns can be set and separated by spaces. If no value is passed, the default value is used.| `"*linear*"` `"*attention.*"` `"*mlp.*"` |
| `--metrics` | `str` | `"kurtosis"` | Measurement algorithm used for analysis. The options are `"std"`, `"quantile"`, `"kurtosis"`.| `"kurtosis"` |
| `--calib_dataset` | `str` | `"boolq.jsonl"` | Path of the calibration dataset file. The file can be in JSON or JSONL format and must end with .json or .jsonl. Both absolute and relative paths are supported.|`/path/data.jsonl`|
| `--topk` | `int` | `15` | Number of top K sensitive layers. The value is an integer greater than 0. The recommended value range is 10 to 20.|  `15` |
| `--trust_remote_code` | `bool` | `False` | Whether to trust remote code. You need to ensure the security by yourself. The options are `True` and `False`.| `False` |
| `-h, --help` | - | - | Help information about command line parameters| - |

### Parameter Description

#### model_type supported list {#model_type-supported list}
| model_type                   |
|------------------------------|
| Qwen2.5-7B-Instruct          | 
| Qwen2.5-32B-Instruct         |
| Qwen2.5-72B-Instruct         |
| Qwen2.5-Coder-7B-Instruct    |
| Qwen-QwQ-32B                 |
| Qwen3-8B                     |
| Qwen3-14B                    |
| Qwen3-32B                    | 

- **Unsupported model_type**: If the input model_type is not in the preceding list, the system prints a warning log and automatically uses the default model for processing.
- **Recommendation**: You are advised to use the standard model_type in the preceding list to obtain the optimal analysis effect and compatibility.


#### Path and File Requirements
- **model_path**: The path must exist. You are advised to use an absolute path that contains a valid model file.
- **calib_dataset**:
  - The JSON format is supported. The JSON file contains a list of strings. For details, see the anti_prompt.json file in the lab_calib directory.
  - The JSONL format is supported. Each line contains a JSON object. For details, see the JSONL format in the lab_calib directory, for example, boolq.jsonl.
  - The relative path is used to search for the configured calib_dataset in the `lab_calib` directory.

#### Algorithm selection description
- **std**: standard deviation algorithm, which is easy to calculate and has good performance. It is applicable to common scenarios.
- **quantile**: quantile algorithm, which is insensitive to outliers and is applicable to scenarios with high precision requirements.
- **kurtosis**: kurtosis algorithm, which can identify the distribution characteristics and is applicable to scenarios requiring fine control.


### Analysis algorithm description

#### 1. std (Standard Deviation) - standard deviation algorithm

##### Algorithm Principles
- Calculate the maximum value, minimum value, and standard deviation of the activation value.
- The formula is as follows: `score = max(|max_value|, |min_value|) / std`.
- It reflects the variation degree and range of the data.

##### Application scenarios
- **Recommended for**: common quantization scenarios.
- **Advantages**:
  - The calculation is simple and the performance is good.
  - It is sensitive to data distribution changes.
  - It intuitively reflects the data fluctuation.
- **Features**:
  - The larger the standard deviation, the smaller the score (indicating that the layer is less sensitive to quantization).
  - The larger the data range, the larger the score (indicating that the layer is more sensitive to quantization).


#### 2. quantile (Quantile-based)

##### Algorithm Principles
- Calculate the 1/4 and 3/4 quantiles of the activation value.
- The formula is as follows: `score = 2 * max_abs / 254 / (Q3 - Q1)`.
- The distribution characteristics are evaluated based on the interquartile range (IQR).

##### Application scenarios
- **Recommended for**: scenarios where the tail of the data distribution needs to be considered.
- **Advantages**:
  - It is insensitive to outliers.
  - It reflects the robustness of the data distribution.
  - It is applicable to scenarios with high requirements on quantization accuracy.
- **Features**:
  - The larger the IQR, the smaller the score (indicating that the distribution is more dispersed and less sensitive to quantization).
  - The larger the absolute value of the data, the larger the score (indicating that the layer is more sensitive to quantization).


#### 3. kurtosis (Kurtosis-based) - kurtosis algorithm

##### Algorithm Principles
- Calculates the kurtosis of the activation values.
- The kurtosis formula is as follows: `kurtosis = E[(X-μ)**4] / σ**4 - 3`.
- It reflects the peakness of the data distribution.

##### Application scenarios
- **Recommended for**: scenarios where extreme values in the activation value distribution need to be accurately identified.
- **Advantages**:
  - The degree of the distribution peak can be identified.
  - It is sensitive to extreme values.
  - It is applicable to quantization scenarios that require fine-grained control.
- **Features**:
  - A larger kurtosis value indicates a larger score, which means that the distribution is more concentrated and more sensitive to quantization.
  - A kurtosis value closer to 0 indicates a smaller score, which means that the distribution is closer to normal and less sensitive.


### Example

#### Basic usage
```bash
# Specifying the analysis algorithm and dataset
# model_path indicates the model path.
# calib_dataset indicates the path of the calibration dataset.
msmodelslim analyze \
    --model_type Qwen2.5-7B-Instruct \
    --model_path ${model_path} \
    --metrics quantile \
    --calib_dataset ${calib_dataset} \
    --topk 20 \
    --device cpu
```

#### Custom layer mode

```bash
# Only the attention layer and MLP layer are analyzed.
msmodelslim analyze \
    --model_type Qwen2.5-7B-Instruct \
    --model_path ${model_path} \
    --pattern "*attention*" "*mlp*" \
    --metrics std
```

#### Complete configuration example

```bash
msmodelslim analyze \
    --model_type Qwen2.5-7B-Instruct \
    --model_path ${model_path} \
    --device npu \
    --pattern "*.down_proj*" "*.o_proj*"\
    --metrics kurtosis \
    --calib_dataset ${calib_dataset} \
    --topk 15 \
    --trust_remote_code False
```

### Output Description
The output can be directly printed in the pure YAML format, so that users can directly paste the output to the YAML file.
#### Console output
```
Using the preceding complete configuration as an example, the console output is as follows:
===========LOAD MODEL===========
Load model Qwen2.5-7B-Instruct from /path/Qwen2.5-7B-Instruct to npu success.

===========RUN ANALYSIS===========
    ==========ANALYSIS: Starting Layer Analysis==========
    Analysis metrics: kurtosis
    Layer patterns: ['*.down_proj*', '*.o_proj*']
    Loading calibration dataset: /path/calibration_data.jsonl
    Loaded 48 calibration samples
    Found 56 target layers matching patterns
    Using analysis metrics: kurtosis
    ==========ANALYSIS: Collecting Layer Statistics==========
    Running model inference on 48 calibration samples
    Processing calibration data: 100%
    Computing kurtosis scores: 100%
    ==========ANALYSIS: Analysis Complete==========
    === Layer Analysis Results (kurtosis method) ===
    Patterns analyzed: ['*.down_proj*', '*.o_proj*']
    Total layers analyzed: 56
    Layer Sensitivity Scores (higher score = more sensitive to quantization):
    ...

    === YAML Format for quantization ===
    === End of YAML Format ===
===========ANALYSIS COMPLETE===========
```

## FAQ
### Symptom: The format of the calibration dataset file is incorrect or the file cannot be read.
**Solution:**
1. Ensure that the file is in the supported JSON or JSONL format.
2. Ensure that each record contains the necessary fields.
3. Verify that the file path is correct.
4. Ensure that you have the read permission on the calibration dataset file.

### Symptom: What happens when an unsupported model_type is entered?
**Solution:**
When the input model_type is not in the supported list:
- The system prints a warning log, indicating that the default model is used.
- The default model is automatically used for processing.
- The optimal analysis effect may not be achieved.
- **Suggestion**: You are advised to use the standard model_type in the [model_type support list](#model_type-support list) to obtain the optimal compatibility and analysis precision.

### Symptom: How can the analysis result be applied to the quantization configuration?
**Solution:**
1. Add the high-sensitivity layers to the quantization disabling list to prevent these layers from being quantized.
2. Use a lower quantization accuracy (for example, 8-bit instead of 4-bit) for medium-sensitivity layers.
3. Adjust the quantization strategy based on the analysis result to achieve the optimal balance between accuracy and performance.
