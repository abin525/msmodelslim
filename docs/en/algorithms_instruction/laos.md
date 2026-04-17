# LAOS: W4A4 Quantization Scheme

## Overview

- **Background**: In low-bit quantization scenarios (such as W4A4), the model accuracy drops significantly. The core difficulty is that extreme outliers in weights and activations can significantly distort the quantization interval, resulting in a sharp decrease in numerical representation precision. This issue is difficult to resolve using traditional methods.
- **Core idea**: The core idea is "collaborative optimization". The [QuaRot](quarot.md) and [Iterative Smooth](iterative_smooth.md) technologies are used to smooth the activation distribution, effectively suppressing outliers and creating favorable conditions for subsequent linear quantization. In addition, the [AutoRound](autoround.md) adaptive function is used to determine the optimal rounding policy for different weights, thereby improving the accuracy of large models in low-bit quantization scenarios.

## Preparations

Install the msModelSlim tool. For details, see the [msModelSlim Installation Guide](../install_guide.md).

## Application Requirements

- **Low-bit quantization**: It is suitable for 4-bit quantization in extremely low-bit quantization scenarios.
- **High precision**: High model precision can be maintained even under low-bit conditions.
- **Computing resources**: Additional optimization is required, and the computing cost is higher than that of simple quantization methods.
- **Restrictions**:
  - Sufficient calibration data or training iterations are required to optimize parameters.
  - Due to the API implementation of the QuaRot algorithm, this scheme supports only the Qwen3 dense series models (such as Qwen3-8B/14B/32B) and cannot be generalized to other series models. For details about the restrictions, see "Application Scope and Limitations" in the [QuaRot](quarot.md) section.
  - If online rotation is enabled in the QuaRot configuration, when the inference engine is deployed in TP parallel mode, ensure that the value of `tp_size` is less than or equal to that of `max_tp_size` configured for the QuaRot. Otherwise, the accuracy will be abnormal. For details about the restrictions, see "Application Scope and Limitations" in the [QuaRot](quarot.md) section.

## Function Description

### Ascend AI Processor Support

| Product Series| Supported|
|---------|------|
| Atlas A3 training series/Atlas A3 inference series| ✓ |
| Atlas A2 training products/Atlas 800I A2 inference products| ✓ |
| Atlas inference products| ✗ |

**Note: The algorithm implementation includes the training process, which has certain requirements on the NPU memory. Only devices with NPU memory greater than or equal to 64 GB are supported.**

### YAML configuration example:

```yaml
apiversion: modelslim_v1

default_w8a8_dynamic: &default_w8a8_dynamic
  weight:
    scope: "per_group"
    dtype: "int8"
    symmetric: True
    method: "autoround"
    ext:
      group_size: 256
      scale_dtype: "bfloat16"
  act:
    scope: "per_token"
    dtype: "int8"
    symmetric: True
    method: "minmax"


default_w4a4_dynamic: &default_w4a4_dynamic
  weight:
    scope: "per_group"
    dtype: "int4"
    symmetric: True
    method: "autoround"
    ext:
      group_size: 256
      scale_dtype: "bfloat16"
  act:
    scope: "per_token"
    dtype: "int4"
    symmetric: True
    method: "minmax"


spec:
  process:
    - type: "iter_smooth"
      alpha: 0.9
      scale_min: 1e-5
      symmetric: False
      enable_subgraph_type: [ "ov", "up-down" ]

    - type: "quarot"
      online: True
      block_size: 32
      max_tp_size: 4
      down_proj_online_layers: [ 1,3,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26 ]

    - type: "iter_smooth"
      alpha: 0.9
      scale_min: 1e-5
      symmetric: False
      enable_subgraph_type: [ "norm-linear" ]

    - type: "autoround_quant"
      iters: 400
      enable_minmax_tuning: True
      enable_round_tuning: True
      strategies:
        - qconfig: *default_w8a8_dynamic
          exclude:
            - "*.up_proj"
            - "*.gate_proj"
            - "*.o_proj"
            - "model.layers.{1,3,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26}.mlp.down_proj"

        - qconfig: *default_w4a4_dynamic
          include:
            - "*.up_proj"
            - "*.gate_proj"
            - "*.o_proj"
            - "model.layers.{1,3,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26}.mlp.down_proj"

  save:
    - type: "ascendv1_saver"
      part_file_size: 4

  dataset: boolq.jsonl

```

### YAML Configuration Fields

The configuration fields are derived from the combination of Iterative Smooth, QuaRot, and AutoRound. For details, see [Iterative Smooth YAML Configuration Fields](iterative_smooth.md#yaml-configuration-fields), [QuaRot YAML Configuration Fields](quarot.md#yaml-configuration-fields), and [AutoRound YAML Configuration Fields](autoround.md#yaml-configuration-fields).

## Model adaptation

### Adaptation Procedure

- **Prerequisites**:

  - Ensure that all returned module references are the module objects in the actual model.
  - The module path must be the same as that returned by model.named_modules().

- **Procedure**:

  1. Define the quantization policy in the configuration file. Different quantization policies can be used for different layers.
  2. Use "iter_smooth" and "quarot" in the configuration file to suppress outliers. Pay attention to the sequence of using them. For details, see the configuration file.
  3. Use "autoround_quant" in the configuration file to specify the AutoRound processor and set related parameters.
  4. To use a custom calibration dataset, add the dataset by referring to `msmodelslim/lab_calib` and specify the dataset name in the configuration file.

## FAQ

### 1. Cooperation of multiple outlier suppression methods.

- **Symptom**: In the `process` configuration of the quantization configuration, the `quarot` and `iter_smooth` parameters are set in an incorrect order, which causes a mutually exclusive effect and affects the correctness of the solution execution.
- **Solution**: Strictly follow the outlier configuration order in the example.
