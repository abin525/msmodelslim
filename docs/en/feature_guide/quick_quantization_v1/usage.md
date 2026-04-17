---
toc_depth: 3
---
# One-Click Quantization Guide

## Contents

- [Introduction](#introduction)
- [Preparations](#Preparations)
- [Quick Start](#quick-start)
  - [Command Format](#command-format)
  - [Parameters](#parameters)
  - [Examples](#examples)
- [Advanced Features](#advanced-features)
  - [Layer-wise Quantization and Distributed Layer-wise Quantization](#layer-wise-quantization-and-distributed-layer-wise-quantization)
- [Quantization Configuration Protocols](#quantization-configuration-protocols)
  - [Overview of Configuration Protocols](#overview-of-configuration-protocols)
  - [modelslim_v1 Configuration Details](#modelslim_v1-configuration-details)
  - [multimodal_sd_modelslim_v1 Configuration Details](#multimodal_sd_modelslim_v1-configuration-details)
  - [multimodal_vlm_modelslim_v1 Configuration Details](#multimodal_vlm_modelslim_v1-configuration-details)
  - [modelslim_v0 Configuration Details](#modelslim_v0-configuration-details)
- [Appendix](#appendix)

## Overview

The one-click quantization function is designed for users with no prior knowledge and integrates the quantization capabilities of popular open-source models, offering an out-of-the-box experience. This function supports global quantization command invocation. After specifying the necessary parameters, you can perform the specified quantization operation on the original weights of the target model.

One-click quantization can be used in two ways:

1. **Method 1 (recommended)**: This method is suitable for mainstream model quantization scenarios where the tool already supports the models and users have no special quantization requirements. You can specify the `quant_type` parameter, and the tool will automatically match the most suitable quantization configuration from the best practice library for quantization. For details, see [Quantization Configuration Protocols](#quantization-configuration-protocols).
2. **Method 2**: This method is suitable for scenarios where the model or model quantization method is not included in the best practice library or users have special quantization requirements. You can specify the `config_path` parameter, and the tool will directly use the user-specified custom quantization configuration for quantization. For details, see [Quantization Configuration Protocols](#quantization-configuration-protocols).

## Preparations

Install the msModelSlim tool. For details, see [msModelSlim Installation Guide](../../getting_started/install_guide.md).

## Quick Start

### Syntax

The one-click quantization function is started using the command line. You can run the following command:

```bash
msmodelslim quant [ARGS]
```

After you run the command, the system will match the optimal configuration from the best practice library based on the specified requirements and perform quantization.

**Precautions:**

1. The configuration files in the best practice library are stored in `msmodelslim/lab_practice`.

2. The search priorities of the best practice policy YAML files for one-click quantization are as follows (from high to low):

   - Priority 1: The best practice policy YAML file that uses the model-specific quantization mode and scenario-specific tag ('tag' parameter) is used.
   - Priority 2: The best practice policy YAML file that uses the model-specific quantization mode and ignores the scenario-specific tag ('tag' parameter) is used. In this case, the user is asked whether to use this policy.
   - Priority 3: The default best practice policy YAML file that uses the model-specific quantization mode and ignores the scenario-specific tag ('tag' parameter) is used. In this case, the user is asked whether to use this policy. (The default policy may not guarantee the accuracy.)
   - Priority 4: The best practice policy YAML file that uses the model-recommended quantization mode (W8A8) and scenario-specific tag ('tag' parameter) is used. In this case, the user is asked whether to use this policy.
   - Priority 5: The best practice policy YAML file that uses the model-recommended quantization mode (W8A8) and ignores the scenario-specific tag ('tag' parameter) is used. In this case, the user is asked whether to use this policy.
   - Priority 6: The default best practice policy YAML file that uses the model-recommended quantization mode (W8A8) and ignores the scenario-specific tag ('tag' parameter) is used. In this case, the user is asked whether to use this policy. (The default policy may not guarantee the accuracy.)

3. To print quantization run logs, you can set the following environment variables:

   | Environment Variable                 | Description       | Optional/Required| Scope            |
   |-----------------------|-----------|------|----------------|
   | MSMODELSLIM_LOG_LEVEL | Print logs of the same level and higher levels.| No  | INFO (default), DEBUG|

### Parameters

| Parameter             | Description       | Optional/Required             | Scope                                                                                                                                                                                                                                                                                 |
|-------------------|-----------|-------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| model_path        | Model path.     | Yes               | Type: str                                                                                                                                                                                                                                                                             |
| save_path         | Path for saving quantized weights. | Yes               | Type: str                                                                                                                                                                                                                                                                             |
| device            | Quantization device.     | No               | 1. Type: str<br>2. Reference value: 'npu', 'npu:0,1,2,3', 'cpu'<br>3. The default value is "npu" (single device).<br>4. If distributed layer-wise quantization is enabled in the configuration file and multiple devices are specified (for example, 'npu:0,1,2,3'), the system starts distributed parallel quantization. Check whether the configured algorithm supports distributed execution. For details about the configuration method and algorithm support, see [Layer-wise Quantization and Distributed Layer-wise Quantization](#layer-wise-quantization-and-distributed-layer-wise-quantization).                                                                                          |
| model_type        | Model      | Yes               | 1. Type: str<br>2. The value is case sensitive. For details, see [Foundation Model Support Matrix](../../model_support/foundation_model_support_matrix.md).                                                                                                                                                                                        |  |
| config_path       | Configuration path.   | It cannot coexist with quant_type. | 1. Type: str<br>2. The configuration file is in YAML format.<br>3. Currently, only the configurations verified in the best practice library are supported. If you customize the configuration, msModelSlim is not responsible for the quantization result. For details about the configuration guide, see [Quantization Configuration Protocol](#quantization-configuration-protocol).<br> 4. If config_path is selected, the tag parameter is invalid.                                                                                                                                    |
| quant_type        | Quantization Type     | It cannot coexist with "config_path".| w4a8, w4a8c8, w8a8, w8a8s, w8a8c8, w8a16, w16a16s. For details, see [Foundation Model Support Matrix](../../model_support/foundation_model_support_matrix.md).                                                                                                                                                             |
| tag               | Verifies the specified scenario tag. | No               | 1. Type: str<br> 2. The value is case insensitive. Multiple tags are supported and separated by spaces. You can specify a scenario.<br> 3. Currently, two types of tags are supported. One scenario can be specified for each type. The supported scenarios include the inference engine (such as MindIE, vLLM-Ascend, and SGLang) and the hardware form used for inference (such as Atlas_A2_Inference, Atlas_A3_Inference, Atlas_A2_Training, Atlas_A3_Training, and CPU).<br> 4. If the configuration for verifying the current scenario is not found, the system interacts with the user to determine whether to use the quantization configuration that matches quant_type or model_type.|
| debug | Enables the debug mode.| No| 1. Type: bool. Default value: False.<br>2. After this function is enabled, the context information during quantization is automatically saved to the `save_path/debug_info` directory for troubleshooting and algorithm analysis. For details, see the [Debug Mode User Guide](debug_mode.md).|
| trust_remote_code | Whether to trust the custom code.| No               | 1. Type: bool. Default value: False.<br>2. Ensure the security of the loaded custom code file. Setting this parameter to True may cause security risks.                                                                                                                                                                                                                        |
| h, help           | Help information about command line arguments| No               | -                                                                                                                                                                                                                                                                                   |

### Example

#### Example 1: Use quantization type arguments (recommended).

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

- `${MODEL_PATH}` indicates the path to the original floating-point weights of the Qwen2.5-7B-Instruct model.
- `${SAVE_PATH}` indicates the user-defined path to save the quantized weights.

#### Example 2: Use arguments in the configuration file.

Use a custom configuration file for quantization:

```bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu \
  --model_type ${MODEL_TYPE} \
  --config_path ${CONFIG_PATH} \
  --trust_remote_code ${TRUST_REMOTE_CODE}
```

#### Example 3: Multi-device distributed quantization

Use four NPUs for distributed quantization:

```bash
msmodelslim quant \
  --model_path ${MODEL_PATH} \
  --save_path ${SAVE_PATH} \
  --device npu:0,1,2,3 \
  --model_type ${MODEL_TYPE} \
  --quant_type w8a8 \
  --trust_remote_code True
```

**Note**: Before configuring layer-wise quantization in distributed mode, ensure that the configured algorithm supports distributed execution. For details, see "Layer-wise Quantization and Distributed Layer-wise Quantization" (#Layer-wise Quantization and Distributed Layer-wise Quantization).

## Advanced features

### Layer-wise Quantization and Distributed Layer-wise Quantization

#### Overview

Layer-wise quantization is an important feature of the modelslim_v1 quantization service. By processing the model layer by layer, the memory usage is significantly reduced, making it possible to quantize large models.

On this basis, **distributed layer-wise quantization (DP layer-wise quantization)** significantly improves quantization efficiency by performing data parallelism on multiple devices, while maintaining the low memory advantage of layer-wise quantization.

#### Application scenarios

| Type| Scenario Description| Recommended Solution| Description|
|----------|----------|----------|------|
| Large model quantization| Models with 32 billion or more parameters| Layer-wise quantization| Obvious memory advantage|
| Environment with limited memory| The NPU memory is insufficient to load the entire network.| Layer-wise quantization| Greatly reduced memory requirements|
| Quantization speed| Ultra-large models or large-scale calibration datasets| Distributed layer-wise quantization| Significant acceleration with multi-card parallelism|

#### Working Principles and Advantage Comparison

| Feature| Traditional quantization (model-wise)| Layer-wise quantization (single-card)| Distributed layer-wise quantization (multi-card DP)|
|----------|----------|----------|----------|
| **Processing method**| Entire network processing at the model level| Layer-by-layer sequential processing on a single device| Layer-by-layer parallel processing on multiple devices|
| **Memory usage**| 2 to 3 times the model size| **2 to 3 times the size of a single layer**| **2 to 3 times the size of a single layer**|
| **Quantization efficiency**| Fast (for small models)| Slow (for large models)| **Significantly improved (multi-card parallelism)**|
| **Applicable model**| Small models (< 32 billion parameters)| Large model (≥ 32 bytes)| Ultra-large models or large-scale calibration datasets|

#### Configuration Method

**1. Specify the runner in the configuration file.**

You can specify the `runner` type in the YAML configuration file. For layer-wise quantization and distributed layer-wise quantization, set the runner type to `layer_wise` and `dp_layer_wise`, respectively. If this parameter is set to `auto` (default), the system automatically selects `layer_wise` or `dp_layer_wise` based on the number of devices.

```yaml
apiversion: "modelslim_v1" # Protocol version
spec:
  runner: "dp_layer_wise" # Quantization scheduler type: DP layer-wise scheduler.
  process:
    - type: "linear_quant"
      qconfig:
        act: # Activation quantization configuration
          scope: "per_tensor" # Static quantization flag: The entire tensor shares the same quantization parameters.
          dtype: "int8" # Quantization data type. Default: int8.
          symmetric: false # Whether to perform symmetric quantization. Default: false.
          method: "minmax" # Quantization method. Default: minmax.
        weight: # Weight requantization configuration
          scope: "per_channel" # Weight requantization granularity: per-channel quantization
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

1. **Distributed algorithm support**: When using `dp_layer_wise`, ensure that all processors (such as `linear_quant`) and algorithms (such as `minmax`, `ssz`, `iter_smooth`) support distributed execution.
2. **Acceleration ratio description**: The multi-device acceleration effect is affected by the size of the calibration dataset. If the calibration dataset is too small, the communication overhead may cause insignificant acceleration effect.
3. **Multimodal model restriction**: Distributed layer-wise quantization does not support multimodal models. In multimodal scenarios, use the single-device `layer_wise`.

#### Model adaptation

For details about the supported models of layer-wise quantization, see the foundation models that support one-click quantization in the [foundation model support matrix](../../model_support/foundation_model_support_matrix.md).
Distributed layer-wise quantization is inherited from layer-wise quantization and therefore supports all large language models that are adapted to layer-wise quantization.

**Note**: Distributed layer-wise quantization does not support multi-modal models. For multi-modal models, use single-device layer-wise quantization (`layer_wise`).

#### Algorithm adaptation

Layer-wise quantization (`layer_wise`) supports all algorithms in the ModelSlim V1 architecture.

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

The one-click quantization configuration protocol uses a hierarchical structure design. The entire quantization pipeline is abstracted into a configuration in YAML format, including the version of the quantization service used, pipeline type, quantization processing mode, saving policy, and quantization calibration dataset. Developers only need to focus on the "policy and process" and do not need to hardcode these details in Python.

#### Basic Structure

The basic structure of the YAML configuration file is as follows:

```yaml
apiversion: "modelslim_v1" # Protocol version, which is used to select the version of the backend quantization service.
spec: # Specific quantization service configuration fields.
  runner: "auto" # Type of the quantization scheduler. The default value is auto.
  prior: [ ] # (Optional) List of prephases, which are executed before the main process. Each phase contains the process and dataset.
  process: [ ] # Processor configuration list. Each processor is executed in sequence.
  save: [ ] # Saver configuration list. It defines the method of saving the quantization result.
  dataset: "mix_calib.jsonl" # calibration dataset configuration: The calibration dataset used will be matched from the lab_calib directory.
```

#### Protocol version description

| Parameter          | Mandatory (Yes/No)| Description                                                                                                                                                                 | Description                               |
|--------------|-------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------|
| apiversion   | Yes   | 1. Currently, the following options are supported: `"modelslim_v0"`, `"modelslim_v1"`, `"multimodal_vlm_modelslim_v1"` and `"multimodal_sd_modelslim_v1"`.<br> 2. The tool selects the corresponding quantization service backend based on this field.<br> 3. The configuration fields and parameter requirements may vary with the quantization service version.| This parameter is used to select the version of the backend quantization service. Different quantization services have different configuration protocols.|
| spec         | Yes   | 1. **Pipeline definition**: specifies the type of the quantization pipeline.<br> 2. **Processor configuration**: defines the parameters of various quantization processors.<br>3. **Saving policy**: specifies the saving mode and format of the quantization result.<br>4. **Dataset configuration**: specifies the calibration dataset.                           | Quantization service configuration fields, including all specific parameters such as the quantization policy, processing procedure, and saving mode.                                |

**Protocol version maintenance policies**:

| Protocol Version        | Maintenance Policy| Status |
|--------------|------|-----|
| modelslim_v0 | To be deprecated| Not recommended|
| modelslim_v1 | Gradually improved| Recommended |
| multimodal_vlm_modelslim_v1 | Gradually improved| Recommended |
| multimodal_sd_modelslim_v1 | Gradually improved| Recommended |

### modelslim_v1 configuration

#### Function

modelslim_v1 is a new-generation quantization framework launched by the quantization tool, which is currently evolving rapidly.

Compared with modelslim_v0, modelslim_v1 has the following advantages:

- Independent algorithm implementation and flexible configuration combination.
- Layer-wise quantization is supported, greatly reducing resource consumption.
- It does not depend on the CANN of a specific version.

#### runner: quantization scheduler type

**Function**: Defines the type of the quantization scheduler.
**Type**: `string`.
**Default value**: `"auto"`.

| Option| Description| Application Scenario| Description|
|--------|------|----------|------|
| auto | Automatic selection by the tool| Most scenarios| Automatically selects the optimal policy based on the model size, available memory, and device configuration.|
| layer_wise | Layer-wise quantization| Large models (≥ 32B)| Low memory usage, but adaptation may be required.|
| dp_layer_wise | Distributed layer-wise quantization| Large models (≥ 32B) with multi-device scenarios| Multi-device parallelism, significantly improving quantization efficiency|
| model_wise | Non-layer-wise quantization| Small models (< 32B)| High memory usage, but good compatibility|

#### prior - Pre-processing stage configuration

**Function**: Defines one or more pre-processing stages that are executed before the **main process** (`spec.process`), and are used for algorithms that require multiple stages (for example, the adapt_rotation algorithm).

**Type**: list. Each item is a stage configuration object. 
**Default value**: `[]` (If this parameter is not set, there is no pre-processing stage.)

**Each phase includes:**:

| Field| Type| Description|
|------|------|------|
| process | List| List of processors to be executed in this phase. The format is the same as that of `spec.process`.|
| dataset | Character string, optional| Name of the calibration dataset file used in this phase (matched from the lab_calib directory). If this parameter is left blank, `spec.dataset` is used.|

**Execution sequence**: The processes are executed in sequence based on the phase sequence in `prior`. After all phases are complete, the `spec.process` main process is executed. The pre-stage shares the same model instance with the main process. The pre-stage can transfer the result to the processor in the main process through the context.

**Typical usage**: When using [Adapt Rotation](../../quantization_algorithms/outlier_suppression_algorithms/adapt_rotation.md), place stage 1 in `process` of a phase of `prior` and configure the `dataset` of the phase. Place stage 2 and subsequent quantization in `spec.process`. For details, see the YAML configuration example in the Adapt Rotation document.

#### process: processor configuration field

**Function**: Defines the list of processors for quantization, and executes each processor in sequence.

**Features**:

- **List structure**: The process is a processor list that contains multiple processor configurations. Different processor configurations are distinguished by the type field.
- **Sequential execution**: Processors are executed in sequence in the list.
- **Flexible combination**: Different types of processors can be combined to implement complex quantization policies. However, not all configuration combinations can work properly. The following rules should be followed during the combination. (If you have no experience in using the configuration, see the configuration examples provided in this document or consult professionals for guidance.)
  - Outlier suppression is performed before quantization. For example, when Iterative Smooth and W8A8 quantization are used together, Iterative Smooth is performed before W8A8 quantization.
  - Do not set multiple quantization parameters for the same layer. If the quantization parameters of the same layer are defined multiple times in the configuration file, an error may be reported during running, or the quantization effect may not meet the expectation (for example, the accuracy is abnormal or the quantization function fails).

##### Supported processor table

| Processor| Processor Type| Configuration Example| Configuration Field Details|
| :--- | :--- | :--- | :--- |
| SmoothQuant | Outlier suppression| [SmoothQuant configuration example](../../quantization_algorithms/outlier_suppression_algorithms/smooth_quant.md#YAML configuration example)| [Configuration field details](../../quantization_algorithms/outlier_suppression_algorithms/smooth_quant.md#YAML configuration field details)|
| Iterative Smooth | Outlier suppression| [Iterative Smooth configuration example](../../quantization_algorithms/outlier_suppression_algorithms/iterative_smooth.md#YAML configuration example)| [Configuration fields](../../quantization_algorithms/outlier_suppression_algorithms/iterative_smooth.md#Configuration fields in the YAML file)|
| Flex Smooth Quant | Outlier suppression| [Example of Flex Smooth Quant](../../quantization_algorithms/outlier_suppression_algorithms/flex_smooth_quant.md#Example of the YAML configuration file)| [Configuration fields](../../quantization_algorithms/outlier_suppression_algorithms/flex_smooth_quant.md#Configuration fields in the YAML file)|
| Flex AWQ SSZ | Outlier suppression| [Example of Flex AWQ SSZ](../../quantization_algorithms/outlier_suppression_algorithms/flex_awq_ssz.md#Example of the YAML configuration file)| [Configuration fields](../../quantization_algorithms/outlier_suppression_algorithms/flex_awq_ssz.md#Configuration fields in the YAML file)|
| KV Smooth | Outlier suppression| [Example of KV Smooth](../../quantization_algorithms/outlier_suppression_algorithms/kv_smooth.md#Example of the YAML configuration file)| [Configuration fields](../../quantization_algorithms/outlier_suppression_algorithms/kv_smooth.md#Configuration fields in the YAML file)|
| QuaRot | Outlier suppression| [Example of QuaRot](../../quantization_algorithms/outlier_suppression_algorithms/quarot.md#Example of the YAML configuration file)| [Configuration fields](../../quantization_algorithms/outlier_suppression_algorithms/quarot.md#Configuration fields in the YAML file)|
| linear_quant | Quantization| [Linear quantization configuration example](../../quantization_algorithms/quantization_algorithms/linear_quant.md#YAML configuration example)| [Detailed description of the fields in the linear quantization configuration](../../quantization_algorithms/quantization_algorithms/linear_quant.md#Detailed description of the fields in the YAML configuration)|
| group | Quantization| [Group configuration example](group.md#YAML configuration example)| [Detailed description of the fields in the group configuration](group.md#Detailed description of the fields in the YAML configuration)|
| KVCache Quant | Quantization| [Example of KVCache quantization configuration](../../quantization_algorithms/quantization_algorithms/kvcache_quant.md#YAML configuration example)| [Detailed description of the fields in the KVCache quantization configuration](../../quantization_algorithms/quantization_algorithms/kvcache_quant.md#Detailed description of the fields in the YAML configuration)|
| FA3 Quant | Quantization| [Example of FA3 quantization configuration](../../quantization_algorithms/quantization_algorithms/fa3_quant.md#YAML configuration example)| [Detailed description of the fields in the FA3 quantization configuration](../../quantization_algorithms/quantization_algorithms/fa3_quant.md#Detailed description of the fields in the YAML configuration)|
| Float Sparse | Quantization| [Example of Float Sparse configuration](../../quantization_algorithms/quantization_algorithms/float_sparse.md#YAML configuration example)| [Detailed description of the fields in the Float Sparse configuration](../../quantization_algorithms/quantization_algorithms/float_sparse.md#Detailed description of the fields in the YAML configuration)|
| AutoRound | Quantization| [AutoRound configuration example](../../quantization_algorithms/quantization_algorithms/autoround.md#YAML configuration example)| [Description of AutoRound configuration fields](../../quantization_algorithms/quantization_algorithms/autoround.md#Description of YAML configuration fields)|
| LAOS (W4A4 solution)| Comprehensive solution| [LAOS configuration example](../../quantization_algorithms/quantization_algorithms/laos.md#YAML configuration example)| [Description of LAOS configuration fields](../../quantization_algorithms/quantization_algorithms/laos.md#Description of YAML configuration fields)|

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
| type | Saver type ID.| Fixed value, which is ascendv1_saver, indicating that the saver is in Ascend format.|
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
The following example shows the static quantization configuration of a dense model.

```yaml
apiversion: modelslim_v1 # Protocol version

spec: # Specifications definition
  process: # Processor execution list
    - type: "linear_quant" # Processor type: linear layer quantization
      qconfig:
        act: # Activation value quantization configuration
          scope: "per_tensor" # Static quantization flag: The entire tensor shares quantization parameters.
          dtype: "int8" # Data type: int8
          symmetric: False # Asymmetric quantization: False (commonly used in static quantization)
          method: "minmax" # Quantization method: minmax
        weight: # Weight requantization configuration
          scope: "per_channel" # Weight requantization granularity: per-channel quantization
          dtype: "int8" # Data type: int8
          symmetric: True # Symmetric quantization: True
          method: "minmax" # Quantization method: minmax
      include : ["*"] # Layers to be included. Wildcard characters are supported. Default value: ["*"]
      exclude: ["*down_proj*"] # Excluded layers. Wildcard characters are supported. Default value: []

  save: # Saver configuration list
    - type: "ascendv1_saver" # Save in the standard Ascend V1 format.
      part_file_size: 4 # Size of the weight shard: 4 GB (It is recommended that this be enabled for large models.)
```

The following example shows how to use different quantization policies (hybrid quantization) for different layers of the MoE model.

```yaml
apiversion: modelslim_v1 # Protocol version
                               #
# Define the W8A8 dynamic quantization configuration template.
default_w8a8_dynamic: &default_w8a8_dynamic
  act: # Activation value configuration
    scope: "per_token" # Dynamic quantization flag: Each token has its own quantization parameters.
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
          qconfig: *default_w8a8 # Reference the static quantization template: Use static quantization on the Attention layer to optimize performance.
          include: ["*self_attn*"] # Match layers that contain self_attn.
                               #
        - type: "linear_quant" # Linear layer quantization sub-processor 2
          qconfig: *default_w8a8_dynamic # Reference the dynamic quantization template: Use dynamic quantization on the MLP layer to ensure accuracy.
          include: ["*mlp*"] # Match layers that contain mlp.
          exclude: ["*gate"] # Exclude the gating layer from the above matching.
                               #
  save: # Saver configuration list
    - type: "ascendv1_saver" # Save in the standard Ascend V1 format.
      part_file_size: 4 # Size of the weight shard: 4 GB (It is recommended that this be enabled for large models.)
```

### multimodal_sd_modelslim_v1 configuration details

#### Function

multimodal_sd_modelslim_v1 is a quantization service designed for multimodal generative models (such as WAN 2.1), and is built based on the modelslim_v1 framework.

**Core features**:

- **Multimodal support**: Model optimization for tasks such as text-to-video.
- **Dynamic and static quantization**: Dynamic and static activation quantization are supported to adapt to different input scenarios.
- **Layer-wise processing**: Layer-wise quantization is supported, significantly reducing the GPU memory consumption during quantization of large models.
- **Calibration data caching**: Calibration data can be cached and reused to improve quantization efficiency.

**Applicable model types**:

- WAN 2.1: Supports tasks such as text-to-video.
- Other multimodal generation models: to be supported gradually

**Configuration features:**

- The `multimodal_sd_config` field is supported, which contains model-specific configuration parameters.
- The `dump_config` configuration is supported, which is used to capture and store calibration data.
- The `model_config` configuration is supported, which contains parameters related to model loading and inference.

#### runner: quantization scheduler type

Currently, the multimodal generation model supports only the layer_wise (layer-wise quantization) mode by default, considering the memory usage. By default, runner does not need to be configured. If runner is set to a value other than layer_wise, a warning message is displayed and the value is automatically converted to layer_wise (layer-wise quantization).

#### process: processor configuration field

The configuration of this field is the same as that of modelslim_v1. For details, see [modelslim_v1 Configuration Details/process: processor configuration field](#process---processor configuration field).

#### <span id="save---Saver Configuration Field -sd">save - Saver Configuration Field </span>

**Function**: Defines the list of savers for saving quantization results.

##### mindie_format_saver

**Function**: Saves the model in MindIE-SD format, which is designed for multimodal generation models.

**Configuration example**:

```yaml
spec:
  save:
    - type: "mindie_format_saver" # Saver type. The model is saved in MindIE-SD format.
      part_file_size: 0 # Size of a sharded file (GB). The value 0 indicates that the file is not sharded.
```

**Field description**:

| Field| Description| Description|
|--------|------|------|
| type | Saver type ID.| Fixed value "mindie_format_saver", which is used to identify a saver in MindIE-SD format.|
| part_file_size | Size of a sharded file.| Size of a sharded file, in GB. The value 0 indicates that the file is not sharded.|

#### multimodal_sd_config: configuration field specific to multimodal generation

**Function**: Defines the configuration parameters specific to the multimodal generation model, including the calibration data capture and model loading and inference configurations.

##### dump_config - Calibration data capture configuration

**Function**: Configures the capture mode and storage path of calibration data.

**Configuration example**:

```yaml
spec:
  multimodal_sd_config:
    dump_config:
      enable_dump: True # Whether to enable the loading or dumping of calibration data. Default value: True
      capture_mode: "args" # Data capture mode. Currently, only "args" is supported.
      dump_data_dir: "" # Directory for storing calibration data. If the value is an empty string, the directory is automatically used as the path for saving weights.
```

**Field description**:

| Field| Description| Description                                                                                                           | Option|
|--------|------|---------------------------------------------------------------------------------------------------------------|--------|
| enable_dump | Whether to enable dump.| Controls whether to load and save calibration data. If the value is **False**, calibration data is not loaded or saved. **Note**: When enable_dump is set to False, the tool outputs a log message and **requires interactive confirmation from the user** (enter y to continue or exit to stop). This is to confirm whether the dump data is required in the application scenario. Only in the pure dynamic quantization scenario, the calibration data is not required. In other scenarios, such as static quantization or outlier suppression, the calibration data is required. If the calibration data needs to be dumped, set enable_dump to True.| True (default) or False|
| capture_mode | Data capture mode| Specifies how to capture the input data of the model.                                                                                                | Currently, only "args" is supported. Other modes will be supported in the future.|
| dump_data_dir | Calibration data directory| Specifies the path for retrieving and saving calibration data. If the value is an empty string, the path for saving weights is automatically used. If the calib_data.pth file exists in the specified path, it is directly loaded as the calibration data. If the calib_data.pth file does not exist, the program automatically saves and loads the calibration data using the dump mechanism. **This parameter is valid only when enable_dump is set to True.**| String path|

**Capture mode description**:

- **args**: Captures position parameters, which is applicable to most multi-modal generative models.

##### model_config: model loading and inference configuration

**Function**: Configures parameters related to model loading and inference, which are used to customize the default model loading and inference parameters. The fields and types that can be configured in model_config are subject to the original inference project repository of the multi-modal generative model.

**Configuration example**:

```yaml
spec:
  multimodal_sd_config:
    model_config:
      prompt: "A stylish woman walks down a Tokyo street..." # Calibration prompt
      offload_model: True # Whether to offload the model to the CPU after inference.
      frame_num: 121 # Number of frames generated by the video
      task: "t2v-14B" # Task type
      size: "1280*720" # Generation size
      sample_steps: 50 # Number of sampling steps
      ......
```

**Field description**:

| Field| Description| Description| Option|
|--------|------|------|--------|
| prompt | Calibration prompt| Text description used to generate calibration data.| Character string|
| offload_model | Model offloading| Whether to offload the model to the CPU after inference. This function is enabled when the value is True.| True/False |
| frame_num | Number of generated frames| Number of frames generated by the video.| An integer greater than 0|
| task | Task Type | Specifies the model task type. t2v-14B indicates the text-to-video generation task of the 14B model, and t2v-1.3B indicates the text-to-video generation task of the 1.3B model.| "t2v-14B", "t2v-1.3B" |
| size | Generated size| Size specifications of a video or image| "1280\*720", "832\*480" |
| sample_steps | Sampling steps| Number of sampling steps of the diffusion model| An integer greater than 0|

#### dataset - Calibration dataset configuration

The calibration dataset cannot be configured using the dataset field. The quantization calibration data processing method of the multimodal generation model is significantly different from that of the large language model. Therefore, the system checks whether the calibration data named "calib_data.pth" exists in the specified dump_data_dir directory and then loads the data directly or automatically obtains and saves the data. For details, see [dump_config - Calibration data capture configuration](#dump_config---Calibration data capture configuration).

#### Example

- W8A8 dynamic quantization of the WAN2.1 model: [wan2_1_w8a8_dynamic.yaml](https://gitcode.com/Ascend/msmodelslim/blob/master/lab_practice/wan2_1/wan2_1_w8a8_dynamic.yaml)

### multimodal_vlm_modelslim_v1 configuration

#### Function

multimodal_vlm_modelslim_v1 is a quantization service designed for the multimodal visual language model (VLM) and is built based on the modelslim_v1 framework.

**Core features:**

- **Multimodal VLM support**: The image-text multimodal understanding model is optimized.
- **Layer-wise processing**: The layer-wise quantization policy is used to significantly reduce the GPU memory consumption during quantization of large models.
- **Multiple dataset formats**: Multimodal calibration datasets in image directories and custom text prompts in JSON/JSONL format are supported.

**Applicable model types**:

- Qwen2.5-Omni series: multimodal end-to-end models (text/image/audio/video), such as Qwen2.5-Omni-7B
- Qwen3-VL-MoE series: multimodal models such as Qwen3-VL-235B-A22B and Qwen3-VL-30B-A3B
- Other multimodal VLMs: to be supported in the future

**Configuration features:**

- The `dataset` field supports the configuration of calibration datasets in three modes: mode 1 (index.json/index.jsonl, recommended, supporting multi-modal), mode 2 (image-only directory, which will not evolve in the future), and mode 3 (image directory + single JSON/JSONL file, which will not evolve in the future). For details, see the following section [dataset - Calibration Data Path Configuration](#dataset---Calibration Data Path Configuration).
- The `default_text` field supports the configuration of the default text prompt. (This field is mandatory in mode 2 and is used when the text field is missing in mode 1.)
- By default, the layer_wise mode is used to optimize large-scale multi-modal models.

#### runner: quantization scheduler type

Considering the GPU memory usage, the current multimodal VLM model supports only the layer_wise mode by default. By default, runner does not need to be configured. If runner is set to a value other than layer_wise, a warning message will be displayed and the value will be automatically converted to layer_wise.

#### <span id="process---Processor configuration field -vlm">process - Processor configuration field </span>

The configuration of this field is the same as that of modelslim_v1. For details, see [modelslim_v1 Configuration Details/process: processor configuration field](#process---processor configuration field).

#### default_text - Default text prompt configuration

**Function**: Specifies the default text prompt for all calibration images.
**Type**: `string`
**Default value**: `"Describe this image in detail."`
**Restrictions**: An empty string cannot be used as the text prompt. This field is invalid when the dataset field is set to an image directory that contains JSON/JSONL files (used to describe the custom text prompt of each image).

#### <span id="save---Saver configuration field -vlm">save - Saver configuration field </span>

The configuration of this field is the same as that of modelslim_v1. For details, see [modelslim_v1 Configuration Details/save - Saver configuration field](#save---Saver configuration field).

**Recommended configuration**:

```yaml
spec:
  save:
    - type: "ascendv1_saver" # Saver type. The model is saved in Ascend V1 format.
      part_file_size: 4 # Size of a shard file (GB). It is recommended that a large model be split into shards for storage.
```

#### dataset - Calibration data path configuration

**Function**: Specifies the path of the calibration dataset.

**Type**: `string`

The following three usage modes are supported. `dataset` can be set to a **short name** (found in dataset_dir such as lab_calib), **absolute path**, or **relative path**.

---

**Method 1 (recommended): index.json / index.jsonl**

Points to the **index.json** or **index.jsonl** file, or to a directory that contains only one index.json or index.jsonl file. This mode supports multi-modal (image, audio, and video) data, and the format is standard. Future functions will evolve based on this mode.

- Each line is a JSON object, which **must contain at least `text`** (a non-empty string). If this parameter is not specified, the `default_text` in the configuration is used by default.
- Optional fields (the path must exist if the fields are provided): `image` (.jpg/.jpeg/.png), `audio` (.wav/.mp3) and `video` (.mp4). The path is relative to the directory where the index file is located.

See the following example:

```text
calib_dir/
├── index.jsonl
├── img1.jpg
├── img2.png
└── a.wav
```

index.jsonl example:

```json
{"image": "img1.jpg", "text": "Describe this image."}
{"image": "img2.jpg", "audio": "a.wav", "text": "What is in this picture?"}
```

Configuration example: The `dataset: "/path/to/calib_dir"`, `dataset: "/path/to/index.jsonl"`, or short name is resolved to the preceding path.

---

**Method 2: pure image directory**

The directory contains only image files and does not contain any .json or .jsonl file. All images use the `default_text` in the configuration as the unified text prompt.

**Note**: This method will not evolve in the future. For new scenarios, use method 1.

See the following example:

```text
calibImages/
├── img1.jpg
├── img2.png
└── img3.jpeg
```

Configuration examples:

```yaml
spec:
  dataset: "calibImages" # or absolute/relative path
  default_text: "Describe this image in detail."
```

---

**Method 3: image directory + single .json/.jsonl file (with any file name)**

The directory contains images and a .json or .jsonl file with any file name (the file name is not index.json/index.jsonl), which is used to specify a custom text for each image. Only the image field is supported. The audio/video field is not supported.

**Note**: This method will not evolve in the future. For new scenarios, use method 1.

See the following example:

```text
calibImages/
├── img1.jpg
├── img2.png
├── img3.jpeg
└── calib_data.jsonl
```

Example of calib_data.jsonl:

```json
{"image": "img1.jpg", "text": "What objects are in this image?"}
{"image": "img2.png", "text": "Describe the scene."}
```

Configuration example: `dataset: "calibImages"` or the corresponding path.

#### Example

- Qwen2.5-Omni model W8A8 quantization: [qwen2_5_omni_thinker_w8a8.yaml](https://gitcode.com/Ascend/msmodelslim/blob/master/lab_practice/qwen2_5_omni_thinker/qwen2_5_omni_thinker_w8a8.yaml)
- Qwen3-VL-MoE model W8A8 mixed quantization: [qwen3_vl_moe_w8a8.yaml](https://gitcode.com/Ascend/msmodelslim/blob/master/lab_practice/qwen3_vl_moe/qwen3_vl_moe_w8a8.yaml)

### modelslim_v0 configuration description

#### Function

The modelslim_v0 quantization service consists of old APIs such as Calibrator and AntiOutlier. The configuration protocol (YAML) is basically the same as that of the original Python-API, facilitating smooth migration from the old version.

**Related documents**:

- [Calibrator.md](../../python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/pytorch_Calibrator.md)
- [AntiOutlier.md](../../python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/AntiOutlier.md)

**Note**: The modelslim_v0 protocol version is about to be discarded and is not recommended. You are advised to use the modelslim_v1 or later protocol version.

## Appendixes

### References

- For large models, you can use layer-wise quantization to significantly reduce the GPU memory usage. For details, see [Layer-Wise Quantization and Distributed Layer-Wise Quantization](#layer-wise quantization and distributed layer-wise quantization).
- For details about the algorithms supported by one-click quantization, see [Algorithms Supported by One-Click Quantization V1](../../quantization_algorithms/README.md).

### FAQs

#### Q1: How do I select a proper quantization scheduler?

- **auto**: This is applicable to most scenarios. The tool automatically selects the optimal policy based on the model size, available memory, and device configuration.
- **layer_wise**: This is applicable to models with 32 billion parameters or more and environments with limited memory.
- **dp_layer_wise**: This is applicable to ultra-large models or multi-device scenarios with large calibration datasets.
- model_wise: applicable to small models (< 32B), with the best compatibility

#### Q2: What are the differences between layer-wise quantization and distributed layer-wise quantization?

- **Layer-wise quantization**: Each layer is processed on a single device, and the memory usage is two to three times the size of a single layer.
- **Distributed layer-wise quantization**: Multiple devices process layers in parallel, significantly improving the quantization speed while maintaining the advantage of low memory usage. For details, see [Layer-wise Quantization and Distributed Layer-wise Quantization](#layer-wise-quantization-and-distributed-layer-wise-quantization).

#### Q3: How do I determine whether to use layer-wise quantization?

You are advised to use layer-wise quantization in the following cases:

- Model size > 32 billion parameters
- Insufficient NPU memory
- Memory overflow error occurs during quantization

#### Q4: Is multi-device quantization always faster?

[Azure] Not necessarily. The acceleration effect of multi-device quantization is affected by multiple factors:

- Calibration dataset size: When the calibration dataset is small, the communication overhead may exceed the parallelization gain.
- Number of devices: The speed is not necessarily faster with more devices. You need to select the number of devices based on the actual situation.
- Algorithm support: Only algorithms that support distributed execution can work properly in the multi-device environment. For details, see [Layer-wise Quantization and Distributed Layer-wise Quantization](#layer-wise-quantization-and-distributed-layer-wise-quantization).

#### Q5: How do I select a proper outlier suppression algorithm?

- **Iterative Smooth**: This is the preferred solution. It runs fast and has high accuracy, and is applicable to most W8A8 scenarios.
- **Flex Smooth Quant**: This is an advanced solution. It supports automatic parameter search. You can use it when the Iterative Smooth algorithm does not perform well.
- **Flex AWQ SSZ**: This is a must-have for low-bit quantization. It is designed for scenarios such as INT4/W4A8, and uses real quantizers to evaluate errors, significantly improving accuracy.
- **QuaRot**: This is a rotation quantization algorithm. It eliminates outliers through mathematical rotation and can be used together with other smoothing algorithms to further explore the potential of accuracy.

#### Q6: How do I select a proper quantization algorithm?

- **MinMax**: This is simple and efficient. It is recommended for the INT8 scenario, as it provides the fastest speed while ensuring accuracy.
- **SSZ**: This is an iterative search algorithm. It is recommended for low-bit scenarios such as INT4/W4A8, as it improves accuracy by minimizing quantization errors.
- **AutoRound**: high-precision upper limit. It is applicable to scenarios that are extremely sensitive to precision. Although the running speed is slow, the quantization effect is the closest to that of floating-point.
- **PDMIX**: balanced strategy. It aims to balance the activation quantization accuracy and computing performance during inference.
