# Complete Guide to One-Click Quantization

## Contents

- [Introduction](#introduction)
- [Preparations](#Preparations)
- [Quick Start](#quick-start)
  - [Command Format](#Command Format)
  - [Parameters](#Parameters)
  - [Examples](#Examples)
- [Advanced Features](#Advanced Features)
  - [Layer-wise Quantization and Distributed Layer-wise Quantization](#Layer-wise Quantization and Distributed Layer-wise Quantization)
- [Quantization Configuration Protocols](#Quantization Configuration Protocols)
  - [Overview of Configuration Protocols](#Overview of Configuration Protocols)
  - [modelslim_v1 Configuration Details](#modelslim_v1-Configuration Details)
  - [multimodal_sd_modelslim_v1 Configuration Details](#multimodal_sd_modelslim_v1-Configuration Details)
  - [multimodal_vlm_modelslim_v1 Configuration Details](#multimodal_vlm_modelslim_v1-Configuration Details)
  - [modelslim_v0 Configuration Details](#modelslim_v0-Configuration Details)
- [Appendix](#Appendix)

## Overview

The one-click quantization function is designed for users with no experience in quantization. It integrates the quantization functions of popular open-source models and is ready to use out of the box. This function supports global quantization command calling. After you specify necessary parameters, the specified quantization operation can be performed on the original weights of the target model.

One-click quantization can be used in either of the following ways:

1. **Method 1 (recommended)**: This method is applicable to mainstream model quantization scenarios that are supported by the tool and users have no special quantization requirements. You can specify the `quant_type` parameter, and the tool will automatically match the most suitable quantization configuration from the best practice library for quantization. For details about the quantization configuration, see [Quantization Configuration Protocols](#Quantization Configuration Protocols).
2. **Method 2**: This method is applicable to scenarios where the model or model quantization method is not included in the best practice library or users have special quantization requirements. You can specify the `config_path` parameter, and the tool will directly use the user-defined quantization configuration specified by the user for quantization. For details about the quantization configuration, see [Quantization Configuration Protocols](#Quantization Configuration Protocols).

## Preparations

Install the msModelSlim tool. For details, see [msModelSlim Installation Guide](../../install_guide.md).

## Quick Start

### Syntax

The one-click quantization function is started using the command line. You can run the following command:

```bash
msmodelslim quant [ARGS]
```

After you run the command, the system will match the optimal configuration from the best practice library based on the specified requirements and perform quantization.

**Precautions**:
1. The configuration files in the best practice library are stored in `msmodelslim/lab_practice`.
2. If the optimal configuration is not found in the best practice library, the system asks you whether to use the default configuration, that is, to use `msmodelslim/lab_practice/default/default.yaml` to perform quantization.
3. To print quantization run logs, you can set the following environment variable:

| Environment Variable                 | Description       | Optional| Scope            |
|-----------------------|-----------|------|----------------|
| MSMODELSLIM_LOG_LEVEL | Print logs of the same level and higher levels.| No  | INFO (default), DEBUG|

### Parameters

| Parameter             | Description       | Optional             | Scope                                                                                  |
|-------------------|-----------|-------------------|--------------------------------------------------------------------------------------|
| model_path        | Model path.     | Yes               | Type: str                                                                              |
| save_path         | Path for saving quantized weights. | Yes               | Type: str                                                                              |
| device            | Quantization device.     | No               | 1. Type: str<br>2. Reference value: 'npu', 'npu:0,1,2,3', 'cpu'<br>3. The default value is "npu" (single device).<br>4. If distributed layer-wise quantization is enabled in the configuration file and multiple devices are specified (for example, 'npu:0,1,2,3'), the system starts distributed parallel layer-wise quantization. Check whether the configured algorithm supports distributed execution. For details about the configuration method and algorithm support, see [Layer-wise Quantization and Distributed Layer-wise Quantization](#layer-wise-quantization-and-distributed-layer-wise-quantization).|
| model_type        | Model      | Yes               | 1. Type: str<br>2. The value is case sensitive. For details, see [Foundation Model Support Matrix](../../foundation_model_support_matrix.md).                                              |  |
| config_path       | Specifies the configuration path.   | Either quant_type or quant_type | 1. Type: str<br>2. The configuration file is in YAML format.<br>3. Currently, only the configurations verified in the best practice library are supported. If you customize the configuration, msModelSlim is not responsible for the quantization result. For details about the configuration guide, see [Configuration Protocol Details](#configuration-protocol-details).<br>|
| quant_type        | Quantization Type     | Select either config_path or config_path.| w4a8, w4a8c8, w8a8, w8a8s, w8a8c8 and w8a16, w16a16s. For details, see [Foundation Model Support Matrix](../../foundation_model_support_matrix.md).                                  |
| trust_remote_code | Whether to trust the custom code.| No               | 1. Type: bool. Default value: False.<br>2. Ensure the security of the loaded custom code file. Setting this parameter to True may cause security risks.                         |
| h, help           | Help information about command line parameters| No               |               -            |

### Example

#### Example 1: Use the quantization type parameter (recommended).

Use the one-click quantization function to quantize the Qwen2.5-7B-Instruct model in w8a8 mode.

```bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --model_type Qwen2.5-7B-Instruct \
  --quant_type w8a8 \
  --trust_remote_code True
```

Note that:
- `${MODEL_PATH}` indicates the path of the original floating-point weights of the Qwen2.5-7B-Instruct model.
- `${SAVE_PATH}` indicates the user-defined path for saving the quantized weights.

#### Example 2: Use the configuration file parameter.

Use a custom configuration file for quantization.

```bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --model_type ${MODEL_TYPE} \
  --config_path ${CONFIG_PATH} \
  --trust_remote_code ${TRUST_REMOTE_CODE}
```

#### Example 3: Distributed quantization on multiple devices

Use four NPU cards for distributed quantization.

```bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu:0,1,2,3 \
  --model_type ${MODEL_TYPE} \
  --quant_type w8a8 \
  --trust_remote_code True
```

**Note**: Before configuring layer-wise quantization in distributed mode, ensure that the configured algorithm supports distributed execution. For details, see "Layer-wise Quantization and Distributed Layer-wise Quantization".

## Advanced features

### Layer-wise Quantization and Distributed Layer-wise Quantization

#### Overview

Layer-wise quantization is an important feature of the modelslim_v1 quantization service. By processing the model layer by layer, the memory usage is significantly reduced, making it possible to quantize large models.

Based on this, **distributed layer-wise quantization (DP Layer-wise Quantization)** significantly improves quantization efficiency by performing data parallelism on multiple devices, while maintaining the low memory advantage of layer-wise quantization.

#### Application scenarios

| Type| Scenario Description| Recommended Solution| Description|
|----------|----------|----------|------|
| Large model quantization| Models with 32 billion or more parameters| Layer-wise quantization| Obvious memory advantage|
| Environment with limited memory| The NPU memory is insufficient to load the entire network.| Layer-wise quantization| Greatly reduced memory requirements|
| High quantization speed| Ultra-large models or large-scale calibration datasets| Distributed layer-wise quantization| Significant acceleration by multi-device parallelism|

#### Working Principles and Advantage Comparison

| Feature| Traditional quantization (model-wise)| Layer-wise quantization (single-device)| Distributed layer-wise quantization (multi-device DP)|
|----------|----------|----------|----------|
| **Processing method**| Entire network processing at the model level| Layer-wise sequential processing on a single device| Layer-wise parallel processing on multiple devices|
| **Memory usage**| 2 to 3 times the model size| **2 to 3 times the size of a single layer**| **2 to 3 times the size of a single layer**|
| **Quantization efficiency**| Fast (for small models)| Slow (for large models)| **Significantly improved (multi-device parallelism)**|
| **Applicable model**| Small models (< 32 billion parameters)| Large model (≥ 32 bytes)| Ultra-large models or large-scale calibration datasets|

#### Configuration Method

**1. Specify the runner in the configuration file.**

You can specify the `runner` type in the YAML configuration file. For layer-wise quantization and distributed layer-wise quantization, set the runner type to `layer_wise` and `dp_layer_wise`, respectively. If this parameter is set to `auto` (default), the system automatically selects `layer_wise` or `dp_layer_wise` based on the number of devices.

```yaml
apiversion: "modelslim_v1" # Protocol version
spec:
  runner: "dp_layer_wise" # Quantization scheduler type: DP layer-wise scheduler
  process:
    - type: "linear_quant"
      qconfig:
        act: # Activation quantization configuration.
          scope: "per_tensor" # Static quantization flag: The entire tensor shares quantization parameters.
          dtype: "int8" # Quantization data type. Default: int8.
          symmetric: false # Whether to perform symmetric quantization. Default: false.
          method: "minmax" # Quantization method. Default: minmax.
        weight: # Weight requantization configuration.
          scope: "per_channel" # Weight requantization granularity: per-channel quantization.
          dtype: "int8" # Quantization data type. Default: int8.
          symmetric: true # Whether to perform symmetric quantization. Default: true.
          method: "minmax" # Quantization method. Default: minmax.
      include : ["*"] # Layers to be included. Wildcard characters are supported. Default: ["*"].
```

**2. Configuring the device using command-line parameters**

```bash
# Single-device layer-wise quantization
msmodelslim quant --device npu:0 ...

# Multi-device distributed layer-wise quantization (automatic DP enabled)
msmodelslim quant --device npu:0,1,2,3 ...
```

#### Precautions

1.  **Distributed algorithm support**: When using `dp_layer_wise`, ensure that all processors (such as `linear_quant`) and algorithms (such as `minmax`, `ssz`, `iter_smooth`) support distributed execution.
2.  **Acceleration ratio description**: The multi-device acceleration effect is affected by the size of the calibration dataset. If the calibration dataset is too small, the communication overhead may cause insignificant acceleration effect.
3.  **Multimodal model restriction**: Distributed layer-wise quantization does not support multimodal models. In multimodal scenarios, use the single-device `layer_wise`.

#### Model adaptation

For details about the supported models for layer-wise quantization, see the models that support one-click quantization in the [foundation model support matrix](../../foundation_model_support_matrix.md).
Distributed layer-wise quantization is inherited from layer-wise quantization and therefore supports all large language models that are adapted to layer-wise quantization.

**Note**: Distributed layer-wise quantization does not support multi-modal models. For multi-modal models, use single-device layer-wise quantization (`layer_wise`).

#### Algorithm adaptation

Layer-wise quantization (`layer_wise`) supports all algorithms in the modelslim_v1 architecture.

Currently, distributed layer-wise quantization (`dp_layer_wise`) supports only the following algorithms:

**Outlier suppression algorithm**

| Algorithm Name| Processor Type| Support Status| Description|
|----------|----------|---------|------|
| Iterative Smooth | iter_smooth | ✅ Supported| Fully supports distributed execution.|
| Flex Smooth Quant | flex_smooth | ✅ Supported| Fully supports distributed execution.|

**Quantization algorithms**

| Algorithm Name| Quantization Method| Support Status| Description|
|----------|---------|---------|------|
| MinMax | minmax | ✅ Supported| Fully supports distributed execution.|
| SSZ | ssz | ✅ Supported| Fully supports distributed execution.|

## Quantization Configuration Protocol

### Overview of the Quantization Configuration Protocol

The one-click quantization configuration protocol uses a hierarchical structure design. The entire quantization pipeline is abstracted into a configuration file in YAML format, including the version of the quantization service, pipeline type, quantization mode, saving policy, and calibration dataset. You only need to focus on the policy and process, without hardcoding these details in Python.

#### Basic Structure

The basic structure of the YAML configuration file is as follows:

```yaml
apiversion: "modelslim_v1" # Protocol version, which is used to select the version of the backend quantization service.
spec: # Specific quantization service configuration fields.
  runner: "auto" # Type of the quantization scheduler. The default value is auto.
  process: [ ] # Processor configuration list. Each processor is executed in sequence.
  save: [ ] # Saver configuration list. It defines the method of saving the quantization result.
  dataset: "mix_calib.jsonl" # Calibration dataset configuration: The calibration dataset to be used will be matched from the lab_calib directory.
```

#### Protocol version description

| Parameter          | Mandatory (Yes/No)| Description                                                                                                                                                                 | Description                               |
|--------------|-------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------|
| apiversion   | Yes   | 1. Currently, the following options are supported: `"modelslim_v0"`, `"modelslim_v1"`, `"multimodal_vlm_modelslim_v1"` and `"multimodal_sd_modelslim_v1"`.<br> 2. The tool selects the corresponding quantization service backend based on this field.<br> 3. The configuration fields and parameter requirements of the quantization service may vary with versions.| This field is used to select the version of the backend quantization service. Different quantization services have different configuration protocols.|
| spec         | Yes   | 1. **Pipeline definition**: specifies the type of the quantization pipeline.<br> 2. **Processor configuration**: defines the parameters of various quantization processors.<br>3. **Saving policy**: specifies the method and format for saving the quantization result.<br>4. **Dataset configuration**: specifies the calibration dataset.                           | Quantization service configuration fields, including all specific parameters such as the quantization policy, processing procedure, and saving mode.                                |

**Protocol version maintenance policies**:

| Protocol Version        | Maintenance Policy| Status |
|--------------|------|-----|
| modelslim_v0 | To be deprecated| Not recommended|
| modelslim_v1 | Gradually improved| Recommended |
| multimodal_vlm_modelslim_v1 | Gradually improved| Recommended |
| multimodal_sd_modelslim_v1 | Gradually improved| Recommended |

### modelslim_v1 configuration details

#### Function

modelslim_v1 is a new-generation quantization framework launched by the quantization tool, which is currently evolving rapidly.

Compared with modelslim_v0, modelslim_v1 has the following advantages:

- Independent algorithm implementation and flexible configuration combination.
- Layer-wise quantization is supported, greatly reducing resource consumption.
- It does not depend on the CANN of a specific version.

#### runner - quantization scheduler type

**Function**: Defines the type of the quantization scheduler.
**Type**: `string`.
**Default value**: `"auto"`.

| Option| Description| Application Scenario| Description|
|--------|------|----------|------|
| auto | Automatically selected by the tool| Most scenarios| The optimal policy is automatically selected based on the model size, available memory, and device configuration.|
| layer_wise | Layer-wise quantization| Large models (≥ 32B)| Low memory usage, which may need to be adapted.|
| dp_layer_wise | Distributed layer-wise quantization| Large models (≥ 32B) in multi-device scenarios.| Multi-device parallelism, significantly improving quantization efficiency|
| model_wise | Non-layer-wise quantization| Small model (< 32B)| High memory usage, good compatibility|

#### process - Processor configuration field

**Function**: Defines the list of processors for quantization. Each processor is executed in sequence.

**Characteristics**:

- **List structure**: The process is a processor list, which contains multiple processor configurations. Different processor configurations are distinguished by the type field.
- **Sequential execution**: Processors are executed in sequence according to the order in the list.
- **Flexible combination**: Different types of processors can be combined to implement complex quantization policies. However, not all configuration combinations can work properly. The following rules must be followed during the combination. (If you have no experience in using the processors, see the configuration examples provided in this document or consult professionals for guidance.)
  - Outlier suppression is performed before quantization. For example, when Iterative Smooth and W8A8 quantization are used together, Iterative Smooth is performed before W8A8 quantization.
  - Do not set multiple quantization modes for the same layer. If the quantization parameters of the same layer are defined multiple times in the configuration file, an error may be reported during running, or the quantization effect may not meet the expectation (for example, accuracy exception or quantization failure).

##### Supported processor table

| Processor| Processor Type| Configuration Example| Configuration Field Details|
| :--- | :--- | :--- | :--- |
| SmoothQuant | Outlier suppression| [SmoothQuant configuration example](../../algorithms_instruction/smooth_quant.md#YAML configuration example)| [Configuration field details](../../algorithms_instruction/smooth_quant.md#YAML configuration field details)|
| Iterative Smooth | Outlier suppression| [Iterative Smooth configuration example](../../algorithms_instruction/iterative_smooth.md#YAML configuration example)| [Configuration field details](../../algorithms_instruction/iterative_smooth.md#YAML configuration field details)|
| Flex Smooth Quant | Outlier suppression| [Flex Smooth Quant configuration example](../../algorithms_instruction/flex_smooth_quant.md#YAML configuration example)| [Configuration field details](../../algorithms_instruction/flex_smooth_quant.md#YAML configuration field details)|
| Flex AWQ SSZ | Outlier suppression| [Flex AWQ SSZ Configuration Example](../../algorithms_instruction/flex_awq_ssz.md#YAML configuration example)| [Configuration Field Details](../../algorithms_instruction/flex_awq_ssz.md#YAML configuration field details)|
| KV Smooth | Outlier suppression| [KV Smooth Configuration Example](../../algorithms_instruction/kv_smooth.md#YAML configuration example)| [Configuration Field Details](../../algorithms_instruction/kv_smooth.md#YAML configuration field details)|
| QuaRot | Outlier suppression| [QuaRot Configuration Example](../../algorithms_instruction/quarot.md#YAML configuration example)| [Configuration Field Details](../../algorithms_instruction/quarot.md#YAML configuration field details)|
| linear_quant | Quantization| [Linear Quantization Configuration Example](../../algorithms_instruction/linear_quant.md#YAML configuration example)| [Configuration Field Details](../../algorithms_instruction/linear_quant.md#YAML configuration field details)|
| group | Quantization| [Group Configuration Example](group.md/#YAML configuration example)| [Group Configuration Field Details](group.md/#YAML configuration field details)|
| KVCache Quant | Quantization| [KVCache Quant Configuration Example](../../algorithms_instruction/kvcache_quant.md#YAML configuration example)| [Configuration Field Details](../../algorithms_instruction/kvcache_quant.md#YAML configuration field details)|
| FA3 Quant | Quantization| [FA3 Quant Configuration Example](../../algorithms_instruction/fa3_quant.md#YAML configuration example)| [FA3 Quantization Configuration Fields](../../algorithms_instruction/fa3_quant.md#YAML configuration fields)|
| Float Sparse | Quantization| [Float Sparse Configuration Example](../../algorithms_instruction/float_sparse.md#YAML configuration example)| [Float Sparse Configuration Fields](../../algorithms_instruction/float_sparse.md#YAML configuration fields)|
| AutoRound | Quantization| [AutoRound Configuration Example](../../algorithms_instruction/autoround.md#YAML configuration example)| [AutoRound Configuration Fields](../../algorithms_instruction/autoround.md#YAML configuration fields)|
| LAOS (W4A4 solution)| Comprehensive solution| [LAOS Configuration Example](../../algorithms_instruction/laos.md#YAML configuration example)| [LAOS Configuration Fields](../../algorithms_instruction/laos.md#YAML configuration fields)|

#### save - Saver configuration fields

**Function**: Defines the list of savers for saving quantization results.

##### ascendv1_saver

**Function**: Saves the result in ascendv1 format.

**Configuration example**:

```yaml
spec:
  save:
    - type: "ascendv1_saver" # Saver type: The result is saved in ascendv1 format.
      part_file_size: 4 # Size of the sharded file (GB)
```

**Field description**:

| Field| Description| Description|
|--------|------|------|
| type | Saver type ID| Fixed value "ascendv1_saver", which is used to identify an Ascend format saver.|
| part_file_size | Size of the sharded file| Size of the sharded file, in GB.|

#### dataset - Calibration dataset configuration

**Function**: Specifies the name of the calibration dataset file. The calibration dataset used in the lab_calib directory will be matched.
**Type**: `string`.
**Default value**: `"mix_calib.jsonl"`.

| Attribute| Description|
|------|------|
| File location| lab_calib directory|
| File format| JSONL format|
| Description| Used for the calibration process of activation quantization.|

#### Example

In one-click quantization, the `qconfig.act.scope` field is used to distinguish between **static quantization** and **dynamic quantization**.
- **Static quantization (`per_tensor`)**: The quantization parameters are calculated and fixed during the calibration phase and are not calculated during inference. It features **optimal inference performance** and good hardware compatibility.
- **Dynamic quantization (`per_token`)**: The quantization parameters are dynamically calculated for each token during inference. It features **higher accuracy** and can effectively cope with outlier distribution in activation values.
The following example shows the static quantization configuration of a dense model:

```yaml
apiversion: modelslim_v1 # Protocol version

spec: # Specification definition
  process: # Processor execution list
    - type: "linear_quant" # Processor type: linear layer quantization
      qconfig:
        act: # Activation quantization configuration
          scope: "per_tensor" # Static quantization flag: The entire tensor shares quantization parameters.
          dtype: "int8" # Data type: int8
          symmetric: False # Asymmetric quantization: False (commonly used in static quantization)
          method: "minmax" # Quantization method: minmax
        weight: # Weight requantization configuration
          scope: "per_channel" # Weight requantization granularity: per-channel quantization
          dtype: "int8" # Data type: int8
          symmetric: True # Symmetric quantization: True
          method: "minmax" # Quantization method: minmax
      Layers included in : ["*"] # . Wildcard characters are supported. Default value: ["*"].
      exclude: ["*down_proj*"] # Excluded layers. Wildcards are supported. Default: []

  save: # Saver configuration list
    - type: "ascendv1_saver" # Save the model in the standard Ascend V1 format.
      part_file_size: 4 # Weight shard size: 4 GB (recommended for large models)
```

The following example shows how to use different quantization policies (hybrid quantization) for different layers of the MoE model.

```yaml
apiversion: modelslim_v1 # Protocol version
                               #
# Define the W8A8 dynamic quantization configuration template.
default_w8a8_dynamic: &default_w8a8_dynamic
  act: # Activation value configuration
    scope: "per_token" # Dynamic quantization flag: Each token is quantized independently.
    dtype: "int8" # Data type: int8
    symmetric: True # Symmetric quantization: True
    method: "minmax" # Quantization algorithm: minmax
  weight: # Weight requantization configuration
    scope: "per_channel" # Weight requantization granularity: per-channel quantization
    dtype: "int8" # Data type: int8
    symmetric: True # Symmetric quantization: True
    method: "minmax" # Quantization algorithm: minmax
                               #
# Define the W8A8 static quantization configuration template.
default_w8a8: &default_w8a8 # static quantization template definition
  act: # Activation value configuration
    scope: "per_tensor" # Static quantization flag: All tensors share the same quantization parameters.
    dtype: "int8" # Data type: int8
    symmetric: False # Asymmetric quantization: False (commonly used in static quantization)
    method: "minmax" # Quantization algorithm: minmax
  weight: # Weight requantization configuration
    scope: "per_channel" # Weight requantization granularity: per-channel quantization
    dtype: "int8" # Data type: int8
    symmetric: True # Symmetric quantization: True
    method: "minmax" # Quantization algorithm: minmax
                               #
spec: # Specifications definition
  process: # Processor execution list
    - type: "group" # Use the group processor, which allows different configurations to be applied to different layers.
      configs: # List of sub-processor configurations in the group
        - type: "linear_quant" # Linear layer quantization sub-processor 1
          qconfig: *default_w8a8 # Reference the static quantization template: Use static quantization on the attention layer to optimize performance.
          include: ["*self_attn*"] # Match layers that contain self_attn.
                               #
        - type: "linear_quant" # Linear layer quantization sub-processor 2
          qconfig: *default_w8a8_dynamic # Reference the dynamic quantization template: Use dynamic quantization on the MLP layer to ensure accuracy.
          include: ["*mlp*"] # Match layers that contain mlp.
          exclude: ["*gate"] # Exclude the gating layer from the preceding matching.
                               #
  save: # Saver configuration list
    - type: "ascendv1_saver" # Save in the standard ascendv1 format.
      part_file_size: 4 # Weight shard size: 4 GB (It is recommended that this function be enabled for large models.)
```

### Configuration Details of multimodal_sd_modelslim_v1

#### Function

multimodal_sd_modelslim_v1 is a quantization service designed for multimodal generative models (such as WAN 2.1), and is built based on the modelslim_v1 framework.

**Core features**:

- **Multimodal support**: Model optimization for tasks such as text-to-video.
- **Dynamic and static quantization**: Dynamic and static activation quantization are supported to adapt to different input scenarios.
- **Layer-wise processing**: supports layer-wise quantization, significantly reducing the GPU memory consumption during quantization of large models.
- **Calibration data caching**: supports the caching and reuse of calibration data, improving quantization efficiency.

**Applicable model types**:

- Wan2.1: supports tasks such as text-to-video generation.
- Other multimodal generative models: to be supported gradually in the future.

**Configuration features**:

- The `multimodal_sd_config` field is supported, which contains model-specific configuration parameters.
- The `dump_config` configuration is supported, which is used to capture and store calibration data.
- The `model_config` configuration is supported, which contains parameters related to model loading and inference.

#### runner: quantization scheduler type

Currently, for the memory usage of the GPU, the multimodal generative model supports only the layer_wise (layer-wise quantization) mode by default. By default, runner does not need to be configured. If runner is set to a value other than layer_wise, a warning message is displayed and the value is automatically converted to layer_wise (layer-wise quantization).

#### process: processor configuration field

This configuration field is the same as that of modelslim_v1. For details, see "process: processor configuration field" in the modelslim_v1 configuration description.

#### save: saver configuration field

**Function**: Defines the list of savers for saving quantization results.

##### mindie_format_saver

**Function**: Saves the result in MindIE-SD format, which is designed for multimodal generative models.

**Configuration example**:

```yaml
spec:
  save:
    - type: "mindie_format_saver" # Saver type. The result is saved in MindIE-SD format.
      part_file_size: 0 # Size of a sharded file (GB). The value 0 indicates that the file is not sharded.
```

**Field description**:

| Field| Description| Description|
|--------|------|------|
| type | Saver type identifier| Fixed value "mindie_format_saver", which is used to identify a saver in MindIE-SD format.|
| part_file_size | Size of a sharded file| Size of a sharded file, in GB. The value 0 indicates that the file is not sharded.|

#### multimodal_sd_config: configuration field specific to multimodal generative models

**Function**: Defines the configuration parameters specific to multimodal generative models, including the calibration data capture and model loading and inference configurations.

##### dump_config: configuration for capturing calibration data.

**Function**: Configures the capture mode and storage path of calibration data.

**Configuration example**:

```yaml
spec:
  multimodal_sd_config:
    dump_config:
      capture_mode: "args" # Data capture mode. Currently, only "args" is supported.
      dump_data_dir: "" # Directory for storing calibration data. If the value is an empty string, the weight storage path is automatically used.
```

**Field description**:

| Field| Description| Description                                                                                                           | Option|
|--------|------|---------------------------------------------------------------------------------------------------------------|--------|
| capture_mode | Data capture mode| Specifies how to capture the input data of the model.                                                                                                | Currently, only "args" is supported. Other modes will be extended in the future.|
| dump_data_dir | Calibration data directory| Specifies the path for retrieving and saving calibration data. If the value is an empty string, the weight storage path is automatically used. If the calib_data.pth file exists in the specified path, it is directly loaded as the calibration data. If the calib_data.pth file does not exist, the program automatically saves and loads the calibration data using the dump mechanism.| String path|

**Capture mode description**:

- **args**: Captures position parameters, which is applicable to most multi-modal generative models.

##### model_config - Model Loading and Inference Configuration

**Function**: Configures parameters related to model loading and inference, which are used to customize the default loading and inference parameters of the model. The fields and type restrictions that can be configured in model_config are subject to the original inference project repository of the multi-modal generative model.

**Configuration example**:

```yaml
spec:
  multimodal_sd_config:
    model_config:
      prompt: "A stylish woman walks down a Tokyo street..." # Calibration prompt
      offload_model: True # Whether to offload the model to the CPU after inference.
      frame_num: 121 # Number of frames generated by the video
      task: "t2v-14B" # Task type
      size: "1280*720" # Size of the generated image
      sample_steps: 50 # Number of sampling steps
      ......
```

**Field description**:

| Field| Description| Description| Option|
|--------|------|------|--------|
| prompt | Calibration prompt| Text description used to generate calibration data.| Character string|
| offload_model | Model offloading| Whether to offload the model to the CPU after inference. This function is enabled when the value is True.| True/False |
| frame_num | Generated frames| Number of frames generated by the video| An integer greater than 0|
| task | Task Type | Type of the specified model task. "t2v-14B" indicates the text-to-video generation task of the 14B model, and "t2v-1.3B" indicates the text-to-video generation task of the 1.3B model.| "t2v-14B", "t2v-1.3B" |
| size | Generated size| Size of the video or image| "1280\*720", "832\*480" |
| sample_steps | Sampling steps| Number of sampling steps of the diffusion model| An integer greater than 0|

#### dataset - Calibration dataset configuration

The calibration dataset cannot be configured using the dataset field. The quantization calibration data processing method of the multimodal generation model is significantly different from that of the large language model. Therefore, the system checks whether the calibration data named "calib_data.pth" exists in the specified dump_data_dir directory, and then loads the data directly or automatically obtains and saves the data. For details, see [dump_config - Calibration data capture configuration](#dump_config---Calibration data capture configuration).

#### Example

- W8A8 dynamic quantization of the WAN 2.1 model: [wan2_1_w8a8_dynamic.yaml ](../../../../ lab_practice/wan2_1/wan2_1_w8a8_dynamic.yaml)

### multimodal_vlm_modelslim_v1 configuration

#### Function

multimodal_vlm_modelslim_v1 is a quantization service designed for the multimodal visual language model (VLM) and is built based on the modelslim_v1 framework.

**Core features:**

- **Multimodal VLM support**: The image-text multimodal understanding model is optimized.
- **Layer-wise processing**: The layer-wise quantization policy is used to significantly reduce the GPU memory consumption during quantization of large models.
- **Multiple dataset formats**: Multimodal calibration datasets in image directories and custom text prompts in JSON/JSONL format are supported.

**Applicable model types:**

- Qwen3-VL-MoE series: multimodal models such as Qwen3-VL-235B-A22B and Qwen3-VL-30B-A3B
- Other multimodal VLMs: to be supported in the future

**Configuration features:**

- The `dataset` field can be used to configure the calibration dataset, which can be an image directory path that contains only the image directory path or contains JSON/JSONL files (used to describe the custom text prompt of each image).
- The `default_text` field can be used to configure the custom text prompt of the model.
- By default, the layer_wise (layer-wise quantization) mode is used to optimize large-scale multimodal models.
- Inherits all processor and saver configurations of modelslim_v1.

#### runner: quantization scheduler type

Considering the GPU memory usage, the multimodal VLM model supports only the layer_wise (layer-wise quantization) mode by default. By default, runner does not need to be configured. If runner is set to a value other than layer_wise, a warning message is displayed and the value is automatically converted to layer_wise.

#### process: processor configuration field

The configuration of this field is the same as that of modelslim_v1. For details, see [modelslim_v1 Configuration Details/process: processor configuration field](#process---processor configuration field).

#### default_text: default text prompt configuration

**Function**: Specifies the default text prompt for all calibration images.
**Type**: `string`
**Default value**: `"Describe this image in detail."`
**Restrictions**: An empty string cannot be used as the text prompt. This field is invalid when the dataset field is set to the image directory that contains the JSON/JSONL file (used to describe the custom text prompt of each image).

#### save: saver configuration field

The configuration of this field is the same as that of modelslim_v1. For details, see [modelslim_v1 Configuration Details/save: saver configuration field](#save----saver configuration field).

**Recommended configuration**:

```yaml
spec:
  save:
    - type: "ascendv1_saver" # Saver type. The model is saved in ascendv1 format.
      part_file_size: 4 # Size of a sharded file (GB). It is recommended that the large model be sharded and saved.
```

#### dataset: calibration dataset path configuration

**Function**: Specifies the path of the calibration dataset.

**Type**: `string`

**Supported formats**:

| Format Type                            | Description| Example|
|----------------------------------|------|------|
| Short Name                             | Dataset name in the lab_calib directory| `"calibImages"` |
| Pure image directory                           | Directory path that contains image files (relative or absolute path)| `"/path/to/images"` or `"./images"`|
| Image directory that contains JSON/JSONL files describing the custom text prompt.| Directory path (relative or absolute) containing image files and JSON/JSONL files (used to describe the custom text prompt for each image).| `"/path/to/images"` or `"./images"`|

**JSON/JSONL file format description:**

The entire JSON file must be a valid JSON value (usually an array or object). The following is an example:

```json
[
  {"image": "/path/to/image1.jpg", "text": "Describe this image."},
  {"image": "/path/to/image2.jpg", "text": "What is in this picture?"}
]
```

Each line in the JSONL file is an independent and complete JSON value. The value cannot be split across lines, and cannot be enclosed by commas or square brackets. The following is an example:

```json
{"image": "/path/to/image1.jpg", "text": "Describe this image."}
{"image": "/path/to/image2.jpg", "text": "What is in this picture?"}
```

Field description:
- `image`: image file path (required)
- `text`: text prompt, that is, the prompt text (a non-empty string)

**Example**:

```yaml
spec:
  dataset: "calibImages" # Use the dataset with the short name in the lab_calib directory.
```
...
```yaml
spec:
  dataset: "/path/to/images" # Use the image directory with an absolute path.
```
...
```yaml
spec:
  dataset: "/path/to/images_with_json" # Use the image directory that contains the JSON/JSONL description file.
```

#### Example

- Qwen3-VL-MoE model W8A8 mixed quantization: [qwen3_vl_moe_w8a8.yaml ](../../../../ lab_practice/qwen3_vl_moe/qwen3_vl_moe_w8a8.yaml)

### modelslim_v0 configuration description

#### Function

The modelslim_v0 quantization service consists of old APIs such as Calibrator and AntiOutlier. The configuration protocol (YAML) is basically the same as that of the original Python-API, facilitating smooth migration from the old version.

**Related documents**:

- [Calibrator.md](../../python_api/foundation_model_compression_apis/foundation_model_quantization_apis/pytorch_Calibrator.md)
- [AntiOutlier.md](../../python_api/foundation_model_compression_apis/foundation_model_quantization_apis/AntiOutlier.md)

**Note**: The modelslim_v0 protocol version will be discarded and is not recommended. You are advised to use the modelslim_v1 or later protocol version.

## Appendixes

### References

- For a large model, you can use layer-wise quantization, as described in [Layer-wise Quantization and Distributed Layer-wise Quantization](#layer-wise-quantization-and-distributed-layer-wise-quantization), to significantly reduce the GPU memory usage.
- For details about the algorithms supported by one-click quantization, see [Algorithms Supported by the One-Click Quantization V1 Architecture](../../algorithms_instruction/).

### FAQs

#### Q1: How do I select a proper quantization scheduler?

- **auto**: This mode is applicable to most scenarios. The tool automatically selects the optimal policy based on the model size, available memory, and device configuration.
- **layer_wise**: This mode is applicable to models with 32 billion parameters or more and environments with limited memory.
- **dp_layer_wise**: This mode is applicable to ultra-large models or multi-device scenarios with a large calibration dataset.
- model_wise: applicable to small models (< 32B), with the best compatibility

#### Q2: What are the differences between layer-wise quantization and distributed layer-wise quantization?

- **Layer-wise quantization**: Each layer is processed on a single device. The memory usage is two to three times the size of a single layer.
- **Distributed layer-wise quantization**: Multiple devices process layers in parallel, significantly improving the quantization speed while maintaining the advantage of low memory usage. For details, see [Layer-wise Quantization and Distributed Layer-wise Quantization](#layer-wise-quantization-and-distributed-layer-wise-quantization).

#### Q3: How do I determine whether layer-wise quantization is required?

You are advised to use layer-wise quantization in the following cases:
- Model size > 32B
- Insufficient NPU memory
- Memory overflow error occurs during quantization

#### Q4: Is multi-device quantization always faster?

[Azure] Not necessarily. The acceleration effect of multi-device quantization is affected by multiple factors:
- Calibration dataset size: When the calibration dataset is small, the communication overhead may exceed the parallelization gain.
- Number of devices: The speed is not necessarily faster with more devices. You need to select a proper number of devices based on the actual situation.
- Algorithm support: Only algorithms that support distributed execution can work properly in the multi-device environment. For details, see [Layer-wise Quantization and Distributed Layer-wise Quantization](#layer-wise-quantization-and-distributed-layer-wise-quantization).

#### Q5: How do I select a proper outlier suppression algorithm?

- **Iterative Smooth**: preferred solution. It runs fast and has high accuracy, and is applicable to most W8A8 scenarios.
- **Flex Smooth Quant**: advanced solution. It supports automatic parameter search. You can try this algorithm when the Iterative Smooth algorithm does not work well.
- **Flex AWQ SSZ**: mandatory for low-bit quantization. It is designed for scenarios such as INT4/W4A8. It uses the real quantizer to evaluate the error, significantly improving the accuracy.
- **QuaRot**: rotation-based quantization. It eliminates outliers through mathematical rotation and can be used together with other smoothing algorithms to further explore the potential accuracy.

#### Q6: How do I select a proper quantization algorithm?

- **MinMax**: simple and efficient. It is recommended for the INT8 scenario, as it provides the fastest speed while ensuring accuracy.
- **SSZ**: iterative search. It is recommended for low-bit scenarios such as INT4/W4A8, as it improves accuracy by minimizing quantization errors.
- **AutoRound**: high-precision upper limit. It is applicable to scenarios that are extremely sensitive to accuracy. Although the running speed is slow, the quantization effect is closest to that of floating-point.
- **PDMIX**: balanced strategy. It aims to balance the activation quantization accuracy and computing performance during inference.
