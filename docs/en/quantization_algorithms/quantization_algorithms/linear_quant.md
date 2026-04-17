# Linear Quantization Algorithm

## Overview

Linear quantization is the most fundamental and widely used algorithm category in deep learning model compression.

In msModelSlim, linear quantization is implemented by the `linear_quant` processor, which is dedicated to quantizing the linear layers (`torch.nn.Linear` module) of a model. It supports flexible quantization configuration for the weights and activations of linear layers.

## Principles and Implementation

### Principle

The core of linear quantization is to map a continuous range of floating-point values to a discrete set of values. The basic formula is as follows:

$$Q = \text{clamp}(\text{round}(\frac{V}{S}) + Z, Q_{min}, Q_{max})$$

Where:

- $V$: Original floating-point value.
- $S$ (Scale): Scaling factor, which determines the quantization step.
- $Z$ (Zero-point): Offset (zero point), which is used to handle asymmetric distribution.
- $Q$: Quantized value.

### Implementation

In msModelSlim, linear quantization is implemented by the `linear_quant` processor, which supports flexible quantization configuration for the linear layers (Linear/Dense Layers) of a model. The algorithm is implemented in `msmodelslim/processor/quant/linear.py`.

### Algorithm

Based on the timing of parameter statistics and computation, linear quantization is classified into the following types:

1. **Static Quantization**:
   - **Principles**: Before inference, the activation value distribution is collected using the calibration dataset, and the scale and zero point are calculated and fixed.
   - **Advantages**: The quantization parameters do not need to be dynamically calculated during inference, delivering optimal performance.
   - **Application scenarios**: production environments that are extremely sensitive to inference latency.

2. **Dynamic Quantization**:
   - **Principles**: During inference, the scale and zero point of activations are dynamically calculated for each group of inputs (such as each token or batch).
   - **Advantages**: It can adapt to the distribution changes of input data, and the accuracy is usually significantly higher than that of static quantization.
   - **Application scenario**: scenarios that require high precision and where the activation value distribution of the model changes drastically with the input (such as large language models)

3. **Mixed/Hybrid Quantization**:
   - **Principle**: It combines the advantages of static and dynamic quantization. For example, the **PDMIX** algorithm uses dynamic quantization in the prefilling phase to ensure the accuracy of the first token, and uses static quantization in the decoding phase to improve the generation speed.

## Preparations

Install the msModelSlim tool. For details, see the <xref>msModelSlim Installation Guide</xref>.

## Function Description

### Core differences between static quantization and dynamic quantization

In one-click quantization, the `qconfig.act.scope` field is used to distinguish **static quantization** from **dynamic quantization**.

- **Static quantization (`per_tensor`)**: The quantization parameters (scale and offset) are calculated and fixed in the quantization calibration phase, and are directly used during inference. **Characteristics**: This mode provides the optimal inference performance and the minimum computational overhead. However, the accuracy may be affected when the distribution changes drastically.
- **Dynamic quantization (`per_token`)**: The quantization parameters are calculated in real time for each token during inference. **Characteristics**: This mode provides a finer quantization granularity and can better capture the dynamic distribution of activation values. **Generally, the accuracy is better than that of static quantization**, but it introduces certain real-time computational overheads.
- **PDMIX hybrid quantization (`pd_mix`)**: `per_token` is used in the prefilling phase, and `per_tensor` is used in the decoding phase. **Characteristics**: This mode aims to balance the accuracy and performance, and is especially suitable for accelerating the inference of generative models. For details, see <xref>PDMIX: Hybrid Quantization Algorithm for Activation Values in Different Phases</xref>.

### YAML Configuration Example

#### W8A8 static quantization configuration

```yaml
- type: "linear_quant" # Processor type: linear layer quantization.
  qconfig:
    act: # Activation quantization configuration
      scope: "per_tensor" # Static quantization flag: The entire tensor shares the same quantization parameters.
      dtype: "int8" # Data type: int8
      symmetric: false # Whether to perform symmetric quantization. The value is false. (Asymmetric quantization is recommended for static quantization.)
      method: "minmax" # Quantization method: minmax
    weight: # Weight requantization configuration
      scope: "per_channel" # Weight requantization granularity: per-channel quantization
      dtype: "int8" # Data type: int8
      symmetric: true # Whether to perform symmetric quantization. The value is true.
      method: "minmax" # Quantization method: minmax
  include: : [ "*" ] # Layers to be included. Defaults to ["*"].
  exclude: [ "*down_proj*" ] # Excluded layers. Defaults to [].
```

#### W8A8 dynamic quantization configuration

```yaml
- type: "linear_quant" # Processor type: linear layer quantization.
  qconfig:
    act: # Activation quantization configuration
      scope: "per_token" # Dynamic quantization flag: Each token has its own quantization parameters.
      dtype: "int8" # Data type: int8
      symmetric: false # Whether to perform symmetric quantization. The value is false.
      method: "minmax" # Quantization method: minmax
    weight: # Weight requantization configuration
      scope: "per_channel" # Weight requantization granularity: per-channel quantization
      dtype: "int8" # Data type: int8
      symmetric: true # Symmetric quantization: true
      method: "minmax" # Quantization method: minmax
  include: [ "*mlp*" ] # Only layers with MLP are included.
```

#### W4A8 dynamic quantization configuration

```yaml
- type: "linear_quant" # Processor type: linear layer quantization.
  qconfig:
    act: # Activation quantization configuration
      scope: "per_token" # Dynamic quantization flag: Each token has its own quantization parameters.
      dtype: "int8" # Data type: int8
      symmetric: true # Whether to perform symmetric quantization. The value is true.
      method: "minmax" # Quantization method: minmax
    weight: # Weight requantization configuration
      scope: "per_channel" # Weight requantization granularity: per-channel quantization
      dtype: "int4" # Data type: int4 (low-bit weight requantization)
      symmetric: true # Symmetric quantization: true
      method: "minmax" # Quantization method: minmax
  include : [ "*" ] # All layers are included.
```

### YAML configuration fields

| Field| Description| Type| Description| Example Value|
|--------|------|------|------|--------|
| type | Processor type ID| `string` | Fixed value, which is used to identify a linear layer quantization processor.| `"linear_quant"` |
| qconfig | Quantization configuration parameters| `object` | Includes detailed configurations of activation quantization and weight requantization.| See the detailed configuration below.|
| include | Included layers| `array[string]` | Supports wildcard matching and specifies the layers to be quantized.| `["*"]`, `["*self_attn*"]` |
| exclude | Excluded layers| `array[string]` | Supports wildcard matching and has a higher priority than include.| `["*down_proj*"]` |

#### qconfig.act (activation quantization configuration)

**Function**: Configures the quantization parameters of the activation value.

| Parameter| Description| Option                                      | Description                                                                                                              | Default Value|
|--------|------|-------------------------------------------|------------------------------------------------------------------------------------------------------------------|--------|
| scope | Quantization range| `"per_tensor"`, `"per_token"`, `"pd_mix"` | per_tensor: The entire tensor uses the same parameters.<br>per_token: Each token uses independent parameters (dynamic quantization).<br>pd_mix: per_token during prefilling and per_tensor during decoding.| `"per_tensor"` |
| dtype | Quantization data type| `"int8"`, `"int4"`                        | 8-bit/4-bit integer quantization                                                                                                       | `"int8"` |
| symmetric | Symmetric quantization| `true`, `false`                           | true: symmetric quantization, with zero point being 0<br>false: asymmetric quantization, with zero point being adjustable                                                                          | `false` |
| method | Quantization method| `"minmax"`, `"histogram"`                 | minmax: minmax quantization<br>histogram: histogram quantization                                                                            | `"minmax"` |

#### qconfig.weight (requantization configuration)

**Function**: Configures the quantization parameters of the weight.

| Parameter| Description| Option| Description| Default Value|
|--------|------|--------|------|--------|
| scope | Quantization range| `"per_tensor"`, `"per_channel"` | per_tensor: The entire tensor uses the same parameters.<br>per_channel: Each channel uses independent parameters.| `"per_channel"` |
| dtype | Quantization data type| `"int8"`, `"int4"` | 8-bit/4-bit integer quantization| `"int8"` |
| symmetric | Symmetric quantization| `true`, `false` | true: symmetric quantization, with zero point being 0<br>false: asymmetric quantization, with zero point being adjustable| `true` |
| method | Quantization method| `"minmax"`, `"ssz"`, `"gptq"` | minmax: minmax quantization<br>ssz: ssz requantization<br>gptq: gptq requantization| `"minmax"` |

### Supported quantization algorithms

In the `linear_quant` processor, you can select different quantization algorithms by setting the `method` parameter.

| Algorithm Name| Applicable Object| NEF Overview| Description|
| :--- | :--- | :--- | :--- |
| **MinMax** | Weight/Activation| The most basic quantization algorithm, which determines the quantization range by collecting statistics on the maximum and minimum values. It is simple and efficient, and is preferred in the INT8 scenario.| [MinMax description](minmax.md)|
| **Histogram** | Activation| Analyzes the activation value distribution through histograms and automatically truncates outliers to optimize the quantization range. The accuracy is usually better than that of MinMax.| [Histogram description](histogram_activation_quantization.md)|
| **SSZ** | Weight| Searches for the optimal scaling factor through iteration to minimize the quantization error. It is designed for requantization of low-bit weights such as INT4.| [SSZ description](ssz.md)|
| **GPTQ** | Weight| Compensates for the quantization error in subsequent weights by optimizing column by column to minimize the quantization error.| [GPTQ description](gptq.md)|

### Layer Filtering Mechanism

#### Indicates the filtering rule.

1. **include**: defines the layers to be included. Only the layers that match the include pattern are processed.
2. **exclude**: defines the layers to be excluded. The layers that match the exclude pattern are skipped.
3. **Priority**: The priority of the exclude rule is higher than that of the include rule.

#### Matching patterns (matching patterns of the Unix wildcard)

| Wildcard| Description| Example|
|--------|------|------|
| `*` | Matches any character sequence.| `*self_attn*` matches any string that contains "self_attn".|
| `?` | Matches a single character.| `layer?` Matches "layer1", "layerA", and so on.|
| `[abc]` | Matches any character in the character set.| `layer[123]` matches "layer1", "layer2", and "layer3".|
| `[!abc]` | Matches any character that is not in the character set.| `layer[!123]` matches any string except "layer1", "layer2", and "layer3".|

#### Filtering order

1. **Step 1**: Check whether the layer name matches the include pattern.
    - If include is empty or not set, all layers are included by default.
    - If the layer name does not match any include pattern, the layer is excluded.
2. **Step 2**: Check whether the layer name matches the exclude pattern.
    - If the layer name matches any exclude pattern, the layer is excluded.
    - Even if the layer is included in step 1, it will be excluded in step 2.

### Example

#### Example 1: Basic filtering

```yaml
include: [ "*" ]
exclude: [ "*down_proj*" ]
```

- **Result**: All layers are included, but the layers that contain "down_proj" are excluded.

#### Example 2: Selective inclusion

```yaml
include: [ "*self_attn*", "*mlp*" ]
exclude: [ ]
```

- **Result**: Only the layers that contain "self_attn" or "mlp" are included.

#### Example 3: Complex filtering

```yaml
include: [ "*attention*", "*mlp*" ]
exclude: [ "*down_proj*", "*gate*" ]
```

- **Result**: The layers that contain "attention" or "mlp" are included, but the layers that contain "down_proj" or "gate" are excluded.

#### Example 4: exact match

```yaml
include: [ "model.layers.*.self_attn.*" ]
exclude: [ "model.layers.*.self_attn.down_proj" ]
```

- **Result**: Only the self_attn layer is included, but the down_proj sublayer is excluded.

### Common Layer Name Patterns

#### Common layer names in the Transformer architecture

| Pattern| Description| Typical Usage|
|------|------|----------|
| `*self_attn*` | Self-attention layer| Weight and bias related to the attention mechanism|
| `*mlp*` | Multi-layer perceptron layer| Feed-forward network layer|
| `*attention*` | Attention-related layer| Attention-related components in a broad sense|
| `*ffn*` | Feed-forward network layer| Feed Forward Network |
| `*gate*` | Gating layer| Layers related to the gating mechanism|
| `*down_proj*` | Down projection layer| Dimension-reduction projection layer|
| `*up_proj*` | Up projection layer| Dimension-increasing projection layer|

#### Quantization policy suggestions

| Policy| Configuration| Description|
|------|------|------|
| Full quantization| `include: ["*"]` | Quantization of all linear layers|
| Attention layer quantization| `include: ["*self_attn*"]` | Quantization of only self-attention layers|
| MLP layer quantization| `include: ["*mlp*"]` | Quantization of only multi-layer perceptron layers|
| Excluding sensitive layers| `exclude: ["*down_proj*", "*gate*"]` | Excluding layers sensitive to accuracy|

## FAQ

### Quantization combination effectiveness

**Important note**: Not all configuration combinations are valid quantization combinations. When an invalid quantization configuration combination is detected, the `UnsupportedError` exception is thrown.

#### Solution

- The exception information will detail the specific cause of the configuration conflict. Adjust the configuration parameters based on the exception information.

### Layer matching alarm

**Important note**: If the include/exclude mode does not match any layer, the tool will generate an alarm. Pay attention to these alarms.

#### Common causes of matching failures

1. **Layer name mismatch**

   ```yaml
   # ❌ Possible matching failure: The layer name does not contain "self_attn".
   include: ["*self_attn*"]
   # The actual layer name may be "attention", "attn", or "self_attention".
   ```

2. **Incorrect path level**

   ```yaml
   # ❌ Possible matching failure: The path level does not match.
   include: ["model.layers.*.attention"]
   # The actual path may be "layers.*.attention" or "transformer.layers.*.attention".
   ```

3. **Case sensitivity**

   ```yaml
   # ❌ Possible matching failure: The case does not match.
   include: ["*SelfAttn*"]
   # The actual layer name may be "*self_attn*".
   ```

4. **Spelling error**

   ```yaml
   # ❌ Possible matching failure: There is a spelling error.
   include: ["*self_atttn*"] # Spelling error: There is an extra t.
   # The actual layer name may be "*self_attention*".
   
   include: ["*mlp*"] # Possible matching failure: Different models use different names.
   # The actual layer name may be "*ffn*" or "*feed_forward*".
   ```

5. **Not a path to nn.Linear**

   ```yaml
   # ❌ Possible matching failure: A non-linear layer is matched.
   include: ["*gate.weight"]
   # The actual path is to nn.Parameter.
   # LinearQuantProcess processes only the nn.Linear layer. Other layers are ignored.
   ```

#### Troubleshooting

1. **Check the layer name**: Use the model analysis tool to view the actual layer name structure.
2. **Verify the pattern**: Use a simple wildcard pattern for testing.
3. **Debug step by step**: Start from `include: ["*"]` and gradually narrow down the scope.
4. **View logs**: Pay attention to the matching result and alarm information generated by the tool.
    - Matching failure alarm: `patterns are not matched any module, please ensure this is as expected` is displayed.
