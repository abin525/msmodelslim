# Adapt Rotation: Adaptive Rotation Optimization Algorithm

## Overview

- **Overview**: Adapt Rotation is an outlier suppression algorithm used for quantization of large language models. It further optimizes the rotation matrix based on the existing QuaRot algorithm. This algorithm iteratively optimizes the Hadamard rotation matrix in a data-driven calibration manner, so that the reconstructed error of the transformed activation values is reduced during quantization. This effectively suppresses activation outliers and improves the quantization accuracy of low-bit representations.
- **Core idea**: Based on the fixed Hadamard matrix, the algorithm uses the Newton-Schulz iteration to solve the orthogonal polar factor and learns an additional orthogonal rotation matrix R, so that the reconstruction error after quantization and dequantization on the given activation data is minimized.
- **Relationship with QuaRot**: The prerequisite for using Adapt Rotation is that the model has been adapted to the QuaRot API. Adapt Rotation and QuaRot share the same rotation framework and model adaptation API (`QuaRotInterface`). Stage 1 is responsible for optimizing the rotation matrix based on the calibration data. Stage 2 applies the optimized matrix to QuaRot to replace the default Hadamard matrix.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (see../../getting_started/install_guide.md).

## Principles and Implementation

### Principle

1. **Core concepts**:
   - Given the initial Hadamard matrix H and the calibration activation data, the algorithm learns the orthogonal rotation matrix R through iterative optimization.
   - The transformed rotation matrix is `H_adapted = H @ R`, which is orthogonal and maintains computational equivalence.
   - Optimization objective: Minimize the reconstruction loss of the transformed activation values after per-token symmetric quantization and dequantization.

2. **Iterative Hadamard optimization**:
   - The Newton-Schulz iteration is used to solve the orthogonal polar factor of `A.T @ B` and obtain the orthogonal matrix R_step.
   - Cumulative rotation: `R_acc = R_acc @ R_step`.
   - In each step, the activation is rotated, the transformed result is quantized and dequantized per token, and the normalized reconstruction error is calculated.

3. **Two-stage process**:
   - **Stage1**: collects activations of a specified layer (such as `up_proj`), performs Hadamard optimization, obtains the optimized rotation matrix, and stores it in the context mechanism.
   - **Stage2**: reads the optimized rotation matrix from the context mechanism, overwrites the rotation matrix of the corresponding dimension in the QuaRot, and performs the same layer fusion and rotation insertion as the QuaRot.

### Implementation

The algorithm is implemented in `msmodelslim/processor/adapt_rotation/`. The core classes are as follows:

- `AdaptRotationProcessor`: top-level processor, which is distributed to Stage1 or Stage2 based on `stage`.
- `AdaptRotationStage1Processor`: Stage1, which collects activations and optimizes the rotation matrix.
- `AdaptRotationStage2Processor`: Stage2, which inherits `QuaRotProcessor` and uses the optimized rotation matrix from Stage1 to overwrite the original rotation.
- `HadamardOptimizer`: iterative Hadamard optimizer, which is located in `iterative_hadamard_optimization.py`.

#### (1) Stage1 processing

Stage1 runs in the prior phase. The overall process is as follows:

- **Preparation and fusion**: obtains the fusion mapping between LayerNorm and Linear from the adapter, creates an initial Hadamard rotation matrix, and performs fusion between LayerNorm and Linear.
- **Activation collection**: registers a forward hook for the Linear layer to match the `layer_type`, and collects activations in the calibration data during forward propagation scheduling by the Runner.
- **Optimization and transfer**: The activation of each layer is summarized and sampled based on `max_samples`. The optimized rotation matrix is obtained by running Hadamard optimization, and the result is written into the context for stage 2 to use.

#### (2) Stage 2 processing

Stage 2 runs in the main phase and shares the same layer fusion and rotation process with QuaRot.

- **Read and overwrite**: The optimized rotation matrix obtained from stage 1 is read from the context and overwrites the rotation matrix of the corresponding dimension in QuaRot (replacing the default Hadamard matrix).
- **Perform rotation**: Layer fusion and rotation are performed layer by layer according to the preprocess and post_run processes of QuaRot, and the model rotation matrix is inserted.

## Applicable Requirements

- **Model architecture**: The model must support the `QuaRotInterface` API, which is the same as that of QuaRot.
- **Multi-stage configuration**: During algorithm configuration, note that stage 1 usually runs in the prior phase, and stage 2 usually works with the quantization processor in the main phase.
- **Context**: Stage 1 must run under ContextManager to transfer the `adapted_matrix` to stage 2.
- **Quantization configuration**: The `quant_dtype` should be consistent with the activation value type of the downstream quantization (such as linear_quant/autoround_quant). For example, `int4` is used for w4a4, and `int8` is used for w8a8.

## Description

### Usage Description

When used as a processor, `type: "adapt_rotation"` and `stage: 1` or `stage: 2` must be configured. The configuration parameters vary with the stage. Stage 1 is placed in the process list of `spec.prior` and the dataset of this stage is configured. Stage 2 is placed in the main process list of `spec.process`.

```yaml
spec:
  prior:
    - process:
        - type: "adapt_rotation"
          stage: 1
          steps: 20
          quant_dtype: "int4"
          layer_type: ["up_proj"]
          block_size: -1
          max_samples: 2048
      dataset: mix_calib.jsonl # can specify a separate dataset for rotation matrix optimization. If no dataset is specified, the dataset of the main stage is used by default.

  process:
    - type: "adapt_rotation"
      stage: 2
      online: False
      block_size: -1
      down_proj_online_layers: []
      max_tp_size: 4
```

### YAML configuration example

**Multi-stage example (prior + main stage):**

```yaml
apiversion: modelslim_v1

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
  prior:
    - process:
        - type: "adapt_rotation"
          stage: 1
          layer_type: ["up_proj"]
          steps: 20
          quant_dtype: "int4"
          block_size: -1
          max_samples: 2048
      dataset: boolq.jsonl

  process:
    - type: "adapt_rotation"
      stage: 2
      online: False
      block_size: -1
      max_tp_size: 1

    - type: "autoround_quant"
      iters: 400
      enable_round_tuning: true
      strategies:
        - qconfig: *default_w4a4_dynamic
          include:
            - "*.up_proj"
            - "*.gate_proj"

  save:
    - type: "ascendv1_saver"
      part_file_size: 4

  dataset: mix_calib.jsonl
```

### YAML Configuration Fields

#### Stage1 fields

| Field| Description| Type| Description| Default Value|
|--------|------|------|------|--------|
| type | Processor type ID| `string` | The value is fixed to `"adapt_rotation"`.| - |
| stage | Phase ID| `int` | The value is fixed to `1`.| - |
| steps | Number of iterative optimization steps| `int` | Maximum number of iterations for Hadamard optimization| `20` |
| quant_dtype | Quantized activation type| `string` | `"int4"` or `"int8"`. The value must be the same as that of act.dtype in downstream quantization.| `"int4"` |
| layer_type | Substring of the names of activated layers| `array[string]` | Used to match the name of the Linear layer, for example, `["up_proj"]`.| `["up_proj"]` |
| block_size | Block size| `int` | `-1` indicates hidden_dim, or a power of 2 greater than 0.| `-1` |
| max_samples | Maximum number of samples per layer| `int` | Controls the number of activated samples.| `2048` |

#### Stage2 fields

| Field| Description| Type| Description| Default Value|
|--------|------|------|------|--------|
| type | Processor type ID| `string` | The value is fixed to `"adapt_rotation"`.| - |
| stage | Phase ID| `int` | The value is fixed to `2`.| - |
| online | Whether to enable online rotation| `bool` | Same as QuaRot| `False` |
| block_size | Block size| `int` | Same as QuaRot| `-1` |
| down_proj_online_layers | Index of the down_proj layer that uses online rotation| `array[int]` | Same as QuaRot| `[]` |
| max_tp_size | Maximum tensor parallel size| `int` | Same as QuaRot| `4` |

## Model adaptation

The Adapt Rotation reuses the model adaptation APIs of the QuaRot.

- **QuaRotInterface**: This API must be implemented. Both Stage1 and Stage2 depend on `get_ln_fuse_map()` and `get_rotate_map(block_size)`.
- **LAOSOnlineRotationInterface**: This API needs to be implemented only when `online: True` is configured in Stage2.

The adaptation procedure is the same as that of the QuaRot. For details, see [QuaRot Model Adaptation](quarot.md#Model Adaptation).

## FAQ

### 1. Stage1 activation not collected.

**Symptom**: `act_dict is empty`. No activation is collected in the AdaptRotation stage 1.

**Solution**: Check whether the `layer_type` matches the name of the Linear layer in the model, for example, `up_proj` or `gate_proj`.

### 2. The context is empty.

**Symptom**: `adapted_matrix` cannot be obtained in stage 2, and the log displays `context is None` or `no adapted_matrix in context`.

**Solution**: Ensure that stage 1 is executed in the prior phase and `ContextManager` is configured. Stages 1 and 2 must be executed in sequence in the same quantization process.

### 3. quant_dtype is inconsistent with downstream quantization.

**Symptom**: The quantization type used for rotation optimization is different from that in the downstream quantization phase, resulting in accuracy degradation.

**Solution**: Set `quant_dtype` of stage 1 to be the same as that of the downstream `qconfig.act.dtype`. For example, use `int4` for w4a4 and `int8` for w8a8.

### 4. The model adapter is incompatible.

**Symptom**: `adapter does not support QuaRotInterface`.

**Solution**: Ensure that the model adapter implements the `QuaRotInterface` API, which is the same as that of the QuaRot.
