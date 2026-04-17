# KVSmooth: Description of the Outlier Suppression Algorithm for KVCache Quantization

## Overview

- **Problem**: In KVCache quantization, a small number of outliers of the key significantly increase the quantization scale. As a result, the effective bits of most channels are insufficient, causing the attention score to degrade and the generation quality to deteriorate.
- **Objective**: Compress the dynamic range of K to make it easier to quantize, while maintaining numerical stability and accuracy, without changing the expected value of the attention score QK^T.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (see../../getting_started/install_guide.md).

## Principles and Implementation

### Principle

- The activation value `key_states` of the smoothed KVCache is implemented by integrating the scaling coefficient s into the Q/K projection or normalization weight before the RoPE.
    - `K' = K / s`
    - `Q' = Q × s`
    - `Q'K'^T = QK^T` is used, and the attention score remains unchanged. In addition, the dynamic range of K is compressed, and the quantization is more robust.
- Outliers are migrated from `key_states` to `query_states`. During inference, only `key_states` written to the KVCache is quantized, and `query_states` is not quantized.
  Therefore, this migration is acceptable and will not introduce additional quantization errors.
- RoPE rotates channels in pairs, and the channel dimension is paired in pairs. The algorithm first takes the maximum value between paired channels, and then restores the paired structure for scaling.

### Implementation

- The algorithm is implemented in `msmodelslim/processor/kv_smooth`. The processing flow is divided into two phases:
    1. **Preprocessing phase**:
        - The `past_key_values` is encapsulated by injecting an observer, and `key_states` is captured when the attention module calls `Cache.update()`.
        - The observer is used to aggregate the min/max values in the [batch, seq] dimension to obtain the maximum absolute value of each channel at each layer, which is used as the statistical basis for scaling.
    2. **Postprocessing phase:**
        - The scaling vector is calculated based on the maximum value of `|key_states|` and the `weight` (and optional `bias`) of the corresponding module before RoPE is rewritten in fusion mode,
          so that the key_states written to KVCache after RoPE is smoothed. In addition, query_states is amplified accordingly.
            - `state-rope-linear`: The scaling is folded into `k_proj`/`q_proj` along the path of `Linear → RoPE → KVCache`.
            - `state-rope-norm`: The scaling is folded into `k_norm`/`q_norm` along the path of `Norm → RoPE → KVCache`.

## Application Requirements

- **Data dependency on the calibration dataset**: Inference calibration is required to observe the suppression of the scaling factor. If the data distribution of the calibration dataset deviates from the actual service, the effect will be affected.
- **Model implementation restrictions**: The forward attention must accept and use `past_key_values` or `past_key_value`. Otherwise, the suppression of the scaling factor cannot be observed.
- **Restrictions on fusion points**: Currently, fusion is supported for two types of pipelines: `Linear/Norm → RoPE → KVCache`.
- **Restrictions on fusion modules**: The target Linear or Norm submodule must exist and have a writable `weight` (and an optional `bias`). Other custom modules are not supported.
- **RoPE assumption**: By default, the RoPE is used to pair channels for reduction and restoration. If the RoPE structure is not used, exercise caution when evaluating and verifying the algorithm.
- **Quantization method assumption**: The algorithm is based on the assumption that only the `key_states` and `value_states` of the KVCache are quantized, and the `query_states` are not quantized.
  If `query_states` are quantized, exercise caution when evaluating the applicability of this method.

## Function Description

The KVSmooth algorithm is used through the YAML configuration file of ModelSlimV1.

### YAML configuration example

```yaml
spec:
  process:
    - type: "kv_smooth"
      smooth_factor: 1.0 # Controls the degree of smoothing. The value is greater than 0. A larger value indicates more aggressive smoothing.
      Layers included in : ["*"] # . Wildcards are supported.
      Layers excluded from exclude: ["model.layers.0.self_attn"] #. Wildcards are supported.
```

### YAML configuration fields

| Parameter            | Description       | Type       | Default Value        | Description             | Example                            |
|-----------------|-----------|-----------|-------------|-----------------|--------------------------------|
| `type`          | Specifies the processor type.  | str       | "kv_smooth" | The value is fixed to `kv_smooth`.| `"kv_smooth"`                  |
| `smooth_factor` | Controls the degree of smoothing. | float     | 1.0         | The value is greater than 0. A larger value indicates more aggressive smoothing.    | `1.5`                          |
| `include`       | Specifies the module to be smoothed.| List[str] | ["*"]       | Wildcard characters are supported.          | `["model.layers.*.self_attn"]` |
| `exclude`       | Specifies the module that is not allowed to be smoothed.| List[str] | []          | Wildcard characters are supported.          | `["model.layers.0.self_attn"]` |

**Note**:

- `smooth_factor` must be greater than 0.
- `include` and `exclude` support wildcard matching, for example, `"model.layers.*.self_attn"`.
- The priority of `exclude` is higher than that of `include`. That is, if a module matches both include and exclude, the module will be excluded.

## Model adaptation

### APIs and Data Structures

```python
# Fusion mode enumeration
class KVSmoothFusedType(Enum):
    StateViaRopeToNorm = 'state-rope-norm' # Supports fusion of key_states/query_states → Norm.
    StateViaRopeToLinear = 'state-rope-linear' # Supports fusion of key_states/query_states → Linear.


# Information about the KVSmooth unit, which describes the model substructure and fusion mode.
class KVSmoothFusedUnit(BaseModel):
    attention_name: str # Full module name, for example, "model.layers.0.self_attn".
    layer_idx: int # Layer index, for example, 0.
    fused_from_query_states_name: str # Name of the module on the query_states branch before RoPE, for example, "q_proj" or "q_norm".
    fused_from_key_states_name: str # Name of the module on the key_states branch before RoPE, for example, "k_proj" or "k_norm".
    fused_type: KVSmoothFusedType # Fusion type


# Interface for adapting the model to the KVSmooth algorithm
class KVSmoothFusedInterface(ABC):
    # List of all units in the model that can be adapted to the KVSmooth algorithm
    def get_kvsmooth_fused_subgraph(self) -> List[KVSmoothFusedUnit]: ...

    # Obtains the head_dim information.
    def get_head_dim(self) -> int: ...

    # Obtains the num_key_value_groups information.
    def get_num_key_value_groups(self) -> int: ...

    # Obtains the num_key_value_heads information.
    def get_num_key_value_heads(self) -> int: ...
```

### Adaptation Procedure

- **Prerequisites**:
    - The forward attention function must receive `past_key_values` or `past_key_value` through kwargs and internally call `Cache.update()`. Otherwise, the observer cannot work.
    - The target path complies with the `Linear/Norm → RoPE → KVCache` structure.
- **Procedure**:
    1. The model adapter inherits the `KVSmoothFusedInterface` API and implements all methods. For details, see the following:
       `msmodelslim/model/qwen3/model_adapter.py`.
    2. In `get_kvsmooth_fused_subgraph()`, `KVSmoothFusedUnit` is returned for each layer. Specify the following parameters:
        - `attention_name`: the full path (such as `model.layers.{i}.self_attn`) that is consistent with `named_modules()`.
        - `layer_idx`: layer index, used for Cache.update().
        - `fused_from_query_states_name`: name of the `norm` or `linear` submodule on the `query_states` branch before RoPE, for example, `q_proj`.
        - `fused_from_key_states_name`: name of the `norm` or `linear` submodule on the `key_states` branch before RoPE, for example, `k_proj`.
        - `fused_type`: fusion mode, which can be StateViaRopeToNorm or StateViaRopeToLinear.
    3. The global model structure information is provided, including `get_head_dim()`, `get_num_key_value_heads()` and `get_num_key_value_groups()`.

## FAQ

1. **Rollback not hit**
    - **Symptom**: The alarm log contains the description `are not matched any module`.
    - **Solution**: Check whether the `include` or `exclude` parameter is incorrectly set in the complete module name.

2. **Missing header dimension information**
    - **Symptom**: The `UnsupportedError` is thrown, indicating that `get_head_dim`, `get_num_key_value_groups` and `get_num_key_value_heads` are missing.
    - **Solution**: Ensure that the corresponding model adapter implements the `KVSmoothFusedInterface` API. Otherwise, the model is not applicable to the algorithm.

3. **Attention not applicable**
    - **Symptom**: The log contains the alarm `past_key_values and past_key_value both are None`.
    - **Solution**: Check the model file in `Transformers` and ensure that `past_key_values` and `past_key_value` are passed to the `forward` function of the `Attention` layer.
      `past_key_value`. Otherwise, the model is not applicable to the algorithm.

4. **Module names are inconsistent.**
    - **Symptom**: The `ToDoError` is thrown, indicating that `has no submodule`.
    - **Solution**: Check the model adapter and confirm that `fused_from_query_states_na
