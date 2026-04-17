# FA3 Quantization: Flash Attention 3 Activation Quantization Algorithm

## Overview

- **Background**: In long sequences, the intermediate activation Q, K, and V tensors of the attention mechanism occupy a large proportion of the GPU memory. Quantizing these tensors can effectively reduce the GPU memory usage and improve the computing efficiency. However, the activation dynamic range of Q, K, and V is large and the distribution is highly uneven. Direct global quantization may cause severe accuracy drop.
- **Core idea**: Flash Attention 3 (FA3) is a per-head activation quantization algorithm for the attention mechanism. It performs per-head INT8 quantization on the activation of Q, K, and V in the attention mechanism, improving inference performance and reducing GPU memory usage while maintaining model accuracy. FA3 quantization is usually used together with linear quantization to implement the full quantization solution.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide (see../../getting_started/install_guide.md).

## Principles and Implementation

### Principle

- **Quantization objective**: Perform per-head INT8 quantization on the activation values of Q, K, and V in the attention mechanism.
- **Quantization granularity**: per-head (quantization parameters are independently calculated for each attention head), which adapts to the activation distribution differences of different heads.
- **Quantization timing**: Insert quantization nodes at the key positions of Multi-head Latent Attention (MLA) computation.
- **Quantization strategy**:
  - **per-head**: Quantization parameters are independently calculated for each attention head.

Algorithm process:
```
1. Collect activation statistics of each head.
   - Input: activation tensor x, with shape (B, H, S, D)
     where B = batch_size, H = num_heads, S = seq_len, and D = head_dim.
   - Reshape x to (H, N), where N = B * S * D.
   - Collect N data points for each head independently.

2. Use the Recall Window algorithm to find the minimum quantization range for each head.
   - Input: head_data (N,), ratio (default: 0.9999)
   - Sort the N data points: sorted_data = sort(head_data)
   - Calculate the number of target elements: target_num = int(ratio * N)
   - Search for the minimum range using the sliding window:
     * Traverse all possible window start points, i .e., from 0 to (N – target_num).
     * Window range: [sorted_data[i], sorted_data[i + target_num – 1]]
     * Calculate the window length: window_length = sorted_data[i + target_num – 1] – sorted_data[i]
     * Retain the window with the smallest window length.
   - Output: (min_val, max_val) of the head

3. Cross-batch accumulation statistics:
   - For each calibration batch, calculate (min_val, max_val) of the current batch.
   - Update the accumulated statistics to ensure that the quantization range covers all calibration data.
     * min_values[h] = min(min_values[h], current_min[h])
     * max_values[h] = max(max_values[h], current_max[h])

4. Calculate the quantization parameters of each head.
   - Symmetric quantization formula:
     * abs_max[h] = max(abs(min_values[h]), abs(max_values[h]))
     * scale[h] = abs_max[h] / 127
   - Output: quantization parameter q_param
```

### Implementation

- FA3 quantization is implemented in [processor.py](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/processor/quant/fa3/processor.py). The processing flow is divided into three phases:
  1. **Injection phase (preprocess):**
     - Call the `inject_fa3_placeholders()` method of the model adapter.
     - The adapter is responsible for inserting the placeholder `FA3QuantPlaceHolder` at key positions in the MLA computation process.
     - Selective injection can be configured using `include/exclude`.
  2. **Calibration phase (process):**
     - The placeholder is replaced with the listener `_FA3PerheadObserver`.
     - When the calibration data stream passes through the attention layer, the listener collects the activation statistics of each head.
     - The minimum value distribution interval that contains a specified proportion of data is found based on the sliding window idea.
  3. **Fake-quantization deployment phase (postprocess):**
     - Extract the min/max value of each head from the listener.
     - Call `calculate_qparam()` to calculate the symmetric quantization parameters.
     - Create an IR replacement listener.


## Application Requirements

- **Model structure requirements:**
  - The model adapter that supports FA3 must implement `FA3QuantAdapterInterface`.
  - It is applicable to the attention mechanism based on MLA.
  - The activation computation paths of Q, K, and V must be specified to insert quantization nodes.

- **Restrictions on quantization modes:**
  - Currently, only INT8 symmetric quantization is supported.
  - Quantization parameters are fixed after calibration and cannot be dynamically adjusted.

## Function Description


### Supported models

- DeepSeek-R1-0528
- DeepSeek-V3.1

### Usage Description

As a processor

```yaml
- type: "fa3_quant" # Fixed to `fa3_quant`, which is used to specify the processor.
  include: # A string list, which is the matching pattern of the attention layers to be quantized (full path, wildcard `*` supported). By default, all attention layers are quantized.
    - "*"
  exclude: # A string list, which is the matching pattern of the attention layers to be excluded from quantization (full path, wildcard `*` supported). By default, this parameter is left blank.
    - "model.layers.0.self_attn"
```

### YAML configuration example

```yaml
spec:
  process:
    - type: "fa3_quant"
      Attention layers included in include : [ "*" ] # 
      Attention layers excluded from exclude: [ "model.layers.0.self_attn" ] #
```

### Description of YAML configuration fields

| Field | Description              | Data Type     | Default Value| Description                                              |
| ------- | ------------------ | ------------- | ------ | -------------------------------------------------- |
| type    | Processor type ID.    | string        | -      | The fixed value is "fa3_quant", which is used to identify the FA3 quantization processor.|
| include | Included attention layers| array[string] | ["*"]  | Wildcard matching is supported. You can specify the attention layers to be quantized using FA3.     |
| exclude | Excluded attention layers| array[string] | []     | Wildcard matching is supported. The priority of this field is higher than that of include.              |

## Model Adaptation{#Model Adaptation}

### APIs and Data Structures

Currently, the DeepSeek-V3 series models are supported. For other models based on MLA, the corresponding adapters need to be implemented.

```python
# Model Adaptation to the FA3 Quantization Interface
class ModelAdapter(FA3QuantAdapterInterface):
    def inject_fa3_placeholders(
            self,
            root_name: str,
            root_module: nn.Module,
            should_inject: Callable[[str], bool],
    ) -> None: ...
```

### Adaptation Procedure

- **Prerequisites:**
    - The model is based on the Transformer architecture and contains a clear attention layer.
    - The activation values of Q, K, and V in the attention layer can be located in the calculation process.
    - The adapter can access the attention module of the model and modify its forward method.

- **Procedure**:
  For details, see the implementation of [model_adapter.py](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/model/deepseek_v3/model_adapter.py) in DeepSeek.
    1. The model adapter inherits the `FA3QuantAdapterInterface` interface.
    2. Traverse the model and selectively inject the FA3QuantPlaceHolder placeholder as a submodule at the attention layer using `should_inject`.
    3. Locate the critical position where the activation values of Q, K, and V are transferred to the attention calculation. This position is the node where FA3 quantization needs to be inserted.
    4. Wrap the forward method of the attention layer and insert the call to FA3 quantization at the located critical position.
