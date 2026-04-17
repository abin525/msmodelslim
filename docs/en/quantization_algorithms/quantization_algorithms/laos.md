# LAOS: W4A4 Quantization Scheme

## Overview

- **Background**: In low-bit quantization scenarios (such as W4A4), the model accuracy drops significantly. The core difficulty is that extreme outliers in weights and activations can significantly distort the quantization range, resulting in a sharp decrease in numerical representation precision. This issue is difficult to resolve using traditional methods.
- **Core idea**: The core idea is "rotation matrix optimization + low-bit quantization based on rounding offset parameter training". First, the [Adapt Rotation](../outlier_suppression_algorithms/adapt_rotation.md) algorithm is used to optimize the rotation matrix on the Qwen3 dense model (in a phased manner) to effectively suppress outliers. Then, the [AutoRound](autoround.md) algorithm is used to perform low-bit quantization and optimize the rounding offset parameters, thereby improving the accuracy and stability in W4A4 scenarios.

## Preparations

Install the msModelSlim tool. For details, see the [msModelSlim Installation Guide](../../getting_started/install_guide.md).

## Application Requirements

- **Low-bit quantization**: It is suitable for 4-bit quantization in extremely low-bit quantization scenarios.
- **High precision**: It can maintain high model precision under low-bit conditions.
- **Computing resources**: Additional optimization is required, and the computing cost is higher than that of simple quantization methods.
- **Restrictions**:

  - Sufficient calibration data or training iterations are required to optimize parameters. Because iterative optimization is involved, the quantization duration is longer than that of other methods.
  - Currently, this scheme is mainly used for low-bit quantization of Qwen3 dense models (such as Qwen3-8B/14B/32B). It is not guaranteed that this scheme can be generalized to other series of models.

## Function Description

### Support for Ascend AI Processors

| Product Series| Supported|
|---------|------|
| Atlas A3 training products/Atlas A3 inference products| ✓ |
| Atlas A2 training products/Atlas 800I A2 inference products| ✓ |
| Atlas inference products| ✗ |

**Note: The algorithm implementation includes the training process, which has certain requirements on the NPU memory. Only devices with NPU memory greater than or equal to 64 GB are supported.**

### YAML configuration example:

```yaml
apiversion: modelslim_v1

metadata:
  config_id: qwen3-32b-dense-w4a4
  score: 90
  verified_model_types:
    - Qwen3-32B
  label:
    w_bit: 4
    a_bit: 4
    is_sparse: False
    kv_cache: False

default_w8a8_dynamic: &default_w8a8_dynamic
  weight:
    scope: "per_channel"
    dtype: "int8"
    symmetric: true
    method: "autoround"
    ext:
      scale_dtype: "bfloat16"
  act:
    scope: "per_token"
    dtype: "int8"
    symmetric: true
    method: "minmax"
    ext:
      scale_dtype: "bfloat16"


default_w4a4_dynamic: &default_w4a4_dynamic
  weight:
    scope: "per_channel"
    dtype: "int4"
    symmetric: true
    method: "autoround"
    ext:
      scale_dtype: "bfloat16"
  act:
    scope: "per_token"
    dtype: "int4"
    symmetric: true
    method: "minmax"
    ext:
      scale_dtype: "bfloat16"


spec:
  prior:
    - process:
      - type: "adapt_rotation"
        stage: 1
        steps: 20
        layer_type:
          - "up_proj"

  process:
    - type: "adapt_rotation"
      stage: 2
      online: false
      block_size: -1
      max_tp_size: 1

    - type: "autoround_quant"
      iters: 400
      enable_round_tuning: true
      strategies:
        - qconfig: *default_w8a8_dynamic
          include:
            - "*self_attn*"
            - "*.down_proj"
            - "model.layers.{1,2,3,4,5,6,7,8,30,31,32,43,44,45,46,52,60,61,62,63}.mlp.up_proj"
            - "model.layers.{1,2,3,4,5,6,7,8,30,31,32,43,44,45,46,52,60,61,62,63}.mlp.gate_proj"

        - qconfig: *default_w4a4_dynamic
          include:
            - "*.up_proj"
            - "*.gate_proj"
          exclude:
            - "model.layers.{1,2,3,4,5,6,7,8,30,31,32,43,44,45,46,52,60,61,62,63}.mlp.up_proj"
            - "model.layers.{1,2,3,4,5,6,7,8,30,31,32,43,44,45,46,52,60,61,62,63}.mlp.gate_proj"

  save:
    - type: "ascendv1_saver"
      part_file_size: 4

  dataset: laos_calib.jsonl

```

### YAML Configuration Fields

The configuration fields are from the Adapt Rotation and AutoRound processors. For details, see [YAML Configuration Fields of Adapt Rotation](../outlier_suppression_algorithms/adapt_rotation.md) and [YAML Configuration Fields of AutoRound](autoround.md#yaml-configuration-fields).

## Model adaptation

### Adaptation Procedure

- **Prerequisites**:

  - Ensure that all returned module references are the module objects in the actual model.
  - The module path must be the same as that returned by model.named_modules().

- **Procedure**:

  1. Define the quantization policy in the configuration file. Different quantization policies can be used for different layers.
  2. Configure `adapt_rotation` (stage1 + stage2) in the configuration file to optimize the rotation matrix.
  3. Use `autoround_quant` in the configuration file to specify the AutoRound processor and configure related parameters and policy matching rules.
  4. To use a custom calibration dataset, you can add the dataset by referring to `msmodelslim/lab_calib` and specify the dataset name in the configuration file.
