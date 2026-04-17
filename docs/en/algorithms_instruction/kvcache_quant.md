# KVCache Quantization: Cache Quantization Algorithm Description

## Overview

- **Introduction**: The KVCache quantization mechanism. KVCache quantization is usually used together with linear quantization to implement the full quantization solution.
- **Problem**: In large model inference, the key/value states stored in the KVCache occupy a large amount of GPU memory, and the memory usage increases linearly with the sequence length, which becomes the inference bottleneck.
- **Objective**: Quantize the `key_states` and `value_states` written to the KVCache to significantly reduce the cache memory usage while maintaining the generation quality.

## Preparations

Install the msModelSlim tool. For details, see the <i>msModelSlim Installation Guide</i> (../install_guide.md).

## Principles and Implementation

### Principle

- **Quantization objective**: Perform INT8 quantization on the `key_states` and `value_states` written to the KVCache in the attention mechanism.
- **Quantization timing**: When `DynamicCache.update()` is called, the key/value states are intercepted for quantization calibration.
- **Quantization strategy**:
  - **per_channel**: Quantization parameters are calculated based on the hidden layer dimension to balance accuracy and efficiency.
- **Memory optimization**: Theoretically, the cache memory usage can be reduced by about 50% after quantization (FP16 → INT8).

### Implementation

- The algorithm is implemented in `msmodelslim/processor/quant/attention.py`. The processing flow is divided into three phases:
  1. **Detection phase (pre_run)**:
     - Automatically detects the attention layer in the model and identifies the `self_attn` module based on the module naming rules.
     - Creates a `DynamicCacheQuantizer` for each attention layer and configures quantization parameters.
     - Installs a trigger hook at the first layer of the target attention layer to detect the start of inference.
  2. **Calibration phase (runtime)**:
     - The hook mechanism is used to intercept the key/value status when `DynamicCache.update()` is called.
     - Use `DynamicCacheQuantizer` to perform fake-quantization on the cache status and collect quantization statistics.
     - Incremental calibration is supported to adapt to dynamic sequence length changes.
  3. **Fake-quantization deployment phase (postprocess):**
     - Convert the calibrated quantizer into the inference-optimized `FakeQuantDynamicCache` IR.
     - The compatibility with the original cache mechanism is maintained, and the upper-layer inference logic does not need to be modified.

### Quantizer Implementation

#### Core components

```python
# DynamicCacheQuantizer: quantizer in the calibration phase
class DynamicCacheQuantizer(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Transposition: (batch, heads, seq, head_dim) -> (batch, seq, heads, head_dim)
        x = x.transpose(-2, -3)
        # 2. Reshape: adapts to the input format of the quantization algorithm.
        x = x.reshape(-1, x.shape[-1] * x.shape[-2])
        # 3. Quantization: applies fake-quantization to collect statistics.
        x = self.input_quantizer(x)
        # 4. Restore: restores to the original shape.
        return x.transpose(-2, -3)

# FakeQuantDynamicCache: fake-quantization IR in the deployment phase
class FakeQuantDynamicCache(AutoFakeQuantDynamicCache):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Transposition: (batch, heads, seq, head_dim) -> (batch, seq, heads, head_dim)
        x = x.transpose(-2, -3)
        x_shape = x.shape
        # 2. Reshape: adapts to the input format of the quantization algorithm.
        x = x.reshape(-1, x.shape[-1] * x.shape[-2])
        # 3. Quantization: Fake-quantization is performed using fixed quantization parameters.
        x_q_dq = fake_quantize(QStorage(QDType.FLOAT, x), self.x_q_param).value
        # 4. Restoration: The original shape is restored.
        x_q_dq = x_q_dq.reshape(x_shape)
        x_q_dq = x_q_dq.transpose(-2, -3)
        return x_q_dq
```

## Applicable Requirements

- **Model structure restrictions**:
  - The forward function of the attention module must accept a DynamicCache object and call `cache.update()`.
  - The `layer_idx` parameter must be correctly passed to the update API to distinguish quantizers of different layers.
  - Currently, the module class name is used for pattern matching (`*self_attn*`). The custom naming needs to be adapted.

- **Quantization mode restrictions**:
  - Currently, only INT8 quantization is supported.
  - Only the KVCache status is quantized, and the query_states and attention weights are not affected.

- **Memory management restrictions**:
  - The original-precision memory is still required in the fake-quantization phase. The actual memory saving requires support from underlying operators.
  - The quantization parameters themselves occupy a small amount of extra memory.

- **Cache type restrictions**:
  - **DynamicCache**: Transformers standard dynamic cache, which is fully supported.
  - **Custom cache**: The `update(key_states, value_states, layer_idx)` API needs to be implemented in the custom model. The requirements are as follows:
  1. **API requirements**:
   ```python
   class CustomCache:
       def update(self, key_states: torch.Tensor, value_states: torch.Tensor, 
                  layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
           # Returns the updated key_states and value_states.
           pass
   ```
  2. **Hook registration**:
     - The cache object must be passed as a parameter to the `forward` method of the attention module.
     - The system automatically detects the `cache.update` call and registers the quantization hook.

  3. **Passing parameters:**
     - The attention module needs to use the `layer_idx` parameter to indicate the index of the current layer.
     - Nested calls and recursive quantization are supported.
  
## Function Description
### Usage Description

As a processor

```yaml
- type: "dynamic_cache" # Fixed to `dynamic_cache`, which is used to specify the processor.
  qconfig: # Quantization configuration. Per-channel quantization is supported.
    scope: "per_channel" # Quantization granularity. Only per-channel quantization is supported.
    dtype: "int8" # Quantization data type. Currently, int8 is supported.
    symmetric: True # Symmetric quantization. The default value is True.
    method: "minmax" # Quantization method. Currently, minmax is supported.
  include: # List of strings, specifying the attention matching patterns (full path, wildcard `*` supported) that are involved in quantization. By default, all attention layers are involved.
    - "*"
  exclude: # List of strings, specifying the attention matching patterns (full path, wildcard `*` supported) that are excluded from quantization. By default, this parameter is left blank.
    - "model.layers.0.self_attn"
```

### YAML configuration example

```yaml
spec:
  process:
    - type: "dynamic_cache"
      qconfig:
        scope: "per_channel" # Quantization granularity. Only per-channel quantization is supported.
        dtype: "int8" # Quantization data type. Currently, int8 is supported.
        symmetric: true # Whether to use symmetric quantization. The default value is True.
        method: "minmax" # Quantization method. Currently, minmax is supported.
      include : [ "*" ] # Attention layers to be included.
      exclude: [ "model.layers.0.self_attn" ] # Attention layers to be excluded.
```

### YAML configuration fields

| Field| Description| Data Type| Default Value| Description|
|--------|------|----------|--------|------|
| type | Processor type ID.| string | - | The value is fixed at "dynamic_cache", indicating that the object is a KVCache quantization processor.|
| qconfig | KVCache quantization configuration.| object | - | Quantization parameter configuration that contains KVCache.|
| scope | Quantization granularity| string | "per_channel" | Quantization granularity setting. Currently, only "per_channel" is supported, indicating that the quantization parameters are calculated by the hidden layer dimension.|
| dtype | Quantization data type| string | "int8" | Quantized data type. Currently, only "int8" is supported.|
| symmetric | Symmetric quantization switch| boolean | true | Whether to use symmetric quantization. true indicates symmetric quantization, and false indicates asymmetric quantization.|
| method | Quantization method| string | "minmax" | Quantization algorithm. Currently, only the "minmax" algorithm is supported.|
| include | Included attention layers| array[string] | ["*"] | Wildcard matching is supported. This parameter specifies the attention layers to be quantized using KVCache.|
| exclude | Excluded attention layers| array[string] | [] | Wildcard matching is supported. The priority is higher than that of include.|

## List of verified models
- Qwen2.5 series
- Qwen3 series

## FAQ

1. Cache not quantized

Symptom: The cache is not quantized.

Solution: Ensure that the attention forwarding receives a `cache` parameter and `cache.update()` is correctly called.

2. New cache type not supported

Symptom: The new cache type is not supported.

Solution: Ensure that the custom cache implements the standard `update` API and correctly processes the return value.
