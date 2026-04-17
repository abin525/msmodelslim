# Standing High Tuning Algorithm

## Algorithm Overview

Standing High is an automatic tuning algorithm based on the quantization disable layer selection and outlier suppression policies. This algorithm gradually reduces the quantization disable level and tries different outlier suppression policies to find the optimal quantization configuration that meets the accuracy requirement and quantizes as many layers as possible. Quantization disable refers to that some layers are not quantized but are rolled back to the floating-point precision.

## Algorithm Principles

The core idea of the Standing High algorithm is to find the optimal configuration. The algorithm first uses the initial configuration in the configuration file for evaluation. If the accuracy requirement is met, the algorithm directly returns the result. Otherwise, the algorithm uses binary search to quickly locate the minimum disable level that meets the accuracy requirement, and then gradually reduces the number of disable layers through the Standing High process, and searches for the optimal configuration based on different outlier suppression policies. The algorithm uses an adaptive step mechanism to accelerate the search speed when the required configuration is found.

## Algorithm process

### 1. Initialization phase

The algorithm first loads the model and quantization disable layer selector, and then uses the calibration dataset (`template.dataset`) in the configuration file to run the layer selector to determine which layers need to be rolled back to the floating-point precision. The layer selector is implemented based on the analysis of sensitive layers. It analyzes the sensitivity of each layer to the quantization accuracy based on the model structure and calibration dataset, and groups the model layers for subsequent selection of the quantization disable level.

### 2. Initial evaluation

The algorithm uses the initial configuration (`template`) in the configuration file to directly generate and evaluate the quantization configuration. The initial configuration is based on the quantization configuration in `template`. If the configuration meets the accuracy requirement, the algorithm directly returns the result and ends the tuning.

### 3. Binary search for the minimum disable level

If the initial configuration does not meet the accuracy requirement, the algorithm uses binary search to find the minimum disable level that meets the accuracy requirement. The disable level is automatically calculated by the layer selector based on the model structure. A higher level indicates that more layers are rolled back to the floating-point precision. The algorithm performs binary search between disable level 1 and the maximum disable level to quickly locate the minimum disable level that meets the accuracy requirement.

### 4. Standing High process

Starting from the minimum disable level found, the algorithm performs the Standing High process to gradually reduce the number of disable layers (quantizing more layers).

1. **Attempt to reduce the disable level**: Starting from the current disable level, the algorithm attempts to reduce the disable level (reducing the number of layers rolled back to the floating-point precision and quantizing more layers).

2. **Traverse outlier suppression policies**: For each disable level, the algorithm traverses all outlier suppression policies (`anti_outlier_strategies`) defined in the configuration file and attempts to use different policy combinations.

3. **Evaluation configuration**: Quantitative configuration generation and accuracy evaluation are performed for each combination of rollback levels and outlier suppression policies.

4. **Adaptive step**: If a configuration that meets the accuracy requirement is found, the algorithm records the configuration and doubles the step (the maximum step is the current rollback level) to accelerate the search. If none of the policies meets the requirement, the step is reset to 1 and the algorithm continues to try.

5. **Termination condition**: When the step is already 1 and none of the outlier suppression policies meets the requirement, the algorithm returns the previously found optimal configuration.

### 5. Traversal of outlier suppression policies

The algorithm has the memory function when traversing outlier suppression policies. It starts from the last successful policy to improve the search efficiency. The policies are traversed in the order of `anti_outlier_strategies` in the configuration file.

## Key Parameter

### type: policy type

**Function**: Specifies the type of the tuning algorithm. For the Standing High algorithm, this field must be set to `standing_high`.

**Type**: `string`

**Value**: `standing_high`

### anti_outlier_strategies: outlier suppression policy list

List of outlier suppression policies. Each element is a processor configuration list. The algorithm traverses these policy combinations to find the configuration that meets the accuracy requirement.

**Configuration description**:
- An empty list `[]` can be configured, indicating that no outlier suppression policy is used.
- A single outlier suppression policy can be configured, for example, `iter_smooth`.
- A mixed policy of multiple outlier suppression policies can be configured. That is, multiple policies are placed in the same list.

Example:

```yaml
anti_outlier_strategies:
  - [ ] # No outlier suppression policy is used.
  - - type: "iter_smooth" # iter smooth outlier suppression policy
      alpha: 0.5
  - - type: "iter_smooth" # Mixed policy is used.
      alpha: 0.5
    - type: "quarot" # Outlier suppression policy of the QuaRot algorithm
```

### template: basic quantization configuration

The basic quantization configuration template defines the basic configuration of quantization, including the quantization scheduler, processor, saver, and dataset configuration. This configuration is the starting point of tuning. The selection of basic configurations affects the number of tuning iterations to some extent.

**Configuration protocol**: The configuration protocol of the template field is the same as the `spec` field in the one-click quantization configuration protocol. For details, see [One-Click Quantization Configuration Protocol Description](../../feature_guide/quick_quantization_v1/usage.md#Quantization Configuration Protocol Description).

**Core fields**:
- **runner**: quantization scheduler type, which defines the scheduling mode of quantization processing (auto, layer_wise, dp_layer_wise, model_wise, etc.).
- **process**: processor list, which defines the processor configuration of quantization processing (linear_quant, Iterative Smooth, etc.).
- **save**: saver list, which defines the mode for saving quantization results (ascendv1_saver, etc.).
- **dataset**: calibration dataset configuration, which specifies the name of the calibration dataset file.

**Configuration requirements:**
- Must contain only one `linear_quant` processor.
- Can contain other processors (such as the outlier suppression processor).

**Configuration example**:

```yaml
template:
  runner: auto
  process:
    - type: linear_quant
      qconfig:
        act:
          scope: per_tensor
          dtype: int8
          symmetric: false
          method: minmax
        weight:
          scope: per_channel
          dtype: int8
          symmetric: true
          method: minmax
        include: [ "*" ]
        exclude: [ ]
  save:
    - type: ascendv1_saver
      part_file_size: 4
  dataset: mix_calib.jsonl
```

### metadata: policy metadata

**Function**: Defines the metadata of a policy, which is used to identify and classify quantization configurations.

**Field description**:

| Field| Description| Type| Description|
|--------|------|------|------|
| config_id | Configuration ID| string | Quantization configuration identifier.|
| label | Label| object | Quantization configuration label information, including the number of quantization bits and sparsity.|

**Description of the label field**:

| Field| Description| Type| Description|
|--------|------|------|------|
| w_bit | Weight requantization bits| int | Number of bits for weight requantization. For example, 8 indicates 8-bit quantization.|
| a_bit | Activation quantization bits| int | Number of bits for activation quantization. For example, 8 indicates 8-bit quantization.|
| is_sparse | Sparse| bool | Whether to perform sparse quantization|
| kv_cache | Quantize KV cache| bool | Whether to quantize the KV cache|

**Configuration example**:

```yaml
metadata:
  config_id: standing_high
  label:
    w_bit: 8
    a_bit: 8
    is_sparse: false
    kv_cache: false
```

## Algorithm Features

1. **Efficient search mechanism**: The algorithm uses two mechanisms to improve the search efficiency:
   - **Bisection search**: When locating the minimum rollback level, the algorithm uses the bisection search to quickly narrow down the search range.
   - **Adaptive step**: During the peak search, if a configuration that meets the requirements is found, the step is doubled to accelerate the search speed.

2. **Policy memory**: The outlier suppression policy has the memory function. The search starts from the last successful policy, improving the search efficiency.

3. **Step-by-step optimization**: Starting from the minimum rollback level that meets the accuracy requirements, the algorithm gradually reduces the number of rollback layers (quantizing more layers) to find the optimal configuration.

## Example

### Configuration File Example

```yaml
strategy:
  type: standing_high
  anti_outlier_strategies:
    - [ ]
    - - type: "iter_smooth"
        alpha: 0.5
  template:
    runner: auto
    process:
      - type: linear_quant
        qconfig:
          act:
            scope: per_tensor
            dtype: int8
            symmetric: false
            method: minmax
          weight:
            scope: per_channel
            dtype: int8
            symmetric: true
            method: minmax
        include: [ "*" ]
        exclude: [ ]
    save:
      - type: ascendv1_saver
        part_file_size: 4
    dataset: mix_calib.jsonl
  metadata:
    config_id: standing_high
    label:
      w_bit: 8
      a_bit: 8
      is_sparse: false
      kv_cache: false
```

## Algorithm termination conditions

The algorithm terminates in the following cases:

1. **Initial configuration meets the requirements**: If the first outlier suppression policy is used and the configuration that does not set any rollback layer (all layers are quantized) meets the accuracy requirements, the algorithm returns the configuration directly.

2. **Optimal configuration found**: During the peak performance exploration, if the current rollback level is 0 (no rollback layer is set and all layers are quantized) and all outlier suppression policies have been tried, the algorithm returns the best configuration found.

3. **Unable to further optimize**: If the step size is already 1 and all outlier suppression policies do not meet the requirements, the algorithm returns the best configuration found.

## Precautions

1. **Template configuration requirements**: The `template` must contain at least one `linear_quant processor`. Otherwise, a configuration error is reported.

2. **Outlier suppression policy**: At least one outlier suppression policy must be configured. (An empty list can be used, indicating that outlier suppression is not used.)

3. **Rollback level**: The rollback level is automatically calculated by the unquantization layer selector based on the model structure and calibration data. A higher rollback level indicates that more layers are rolled back to floating-point. A rollback level of 0 indicates that all layers are quantized and no layer is rolled back.

4. **Inference engine support**: Pay attention to the support of the inference engine for any rollback. Generally, vLLM-Ascend supports any rollback in single-operator mode, but may not support any rollback when hybrid operators are used. When using the Standing High algorithm, ensure that the configured inference engine (such as vLLM-Ascend) supports the unquantization function.
