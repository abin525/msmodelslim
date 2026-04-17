# AutoRound: Low-bit Quantization Algorithm

## Overview

- **Source**: A low-bit quantization method based on SignSGD, developed by Intel.
- **Background**: Traditional quantization methods (such as rounding) are not the optimal choice for requantization. They often introduce large quantization errors, which significantly reduce model accuracy, especially in low-bit (such as 4-bit or lower) quantization scenarios.
- **Core idea**: By introducing learnable rounding offset parameters, the SignSGD optimizer adaptively adjusts the rounding direction of each weight, and uses the temperature scheduling policy to gradually harden the rounding operation. This effectively reduces the quantization reconstruction error and achieves the optimal balance between model accuracy and compression efficiency in ultra-low-bit scenarios.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide (../../getting_started/install_guide.md).

## Principles and Implementation

The core idea of AutoRound is to optimize the rounding process of weights. Instead of using the simple rounding method, this process adaptively learns the optimal rounding direction (up or down) for each weight based on the SignSGD algorithm, and adjusts the scaling factor and zero point accordingly.

### Core formula

In traditional quantization, the quantization formula of weight W is as follows:

Ŵ = s × clip(⌊W/s + zp⌉, n, m)

where s is the scaling factor, zp is the zero point, and n and m are the upper and lower bounds of the quantized value.

AutoRound introduces learnable rounding offset V and optional scaling factor adjustment parameters α and β on this basis.

`Ŵ = s × clip(⌊W/s + zp + V⌉, n, m)`, `s = (max(W) × α - min(W) × β) / (2^bit - 1)`

where V is used to control the rounding direction, and α and β are used to adjust the scaling factor range.

### Algorithm process

This algorithm is a layer-wise optimization algorithm. The following optimization steps are performed on each decoder layer:

1. **Baseline establishment**: Perform floating-point forward propagation and record the original output as the accuracy baseline.
2. **Parameter initialization**: Initialize the scaling factor and rounding offset, and introduce them as trainable parameters into the quantization process.
3. **Quantization reconstruction**: Perform quantization and dequantization operations, and perform forward propagation to obtain the quantization result.
4. **Loss calculation**: Compare the quantized output with the floating-point output and calculate the reconstruction loss.
5. **Parameter update**: The scaling factor and rounding offset are updated using the SignSGD optimizer.
6. **Iterative optimization**: Steps 1 to 5 are repeated until the convergence condition is met or the maximum number of iterations is reached.
7. **Final quantization**: The optimal parameters obtained after iterative training are used to obtain the final quantized weights.

### Implementation

- The algorithm is implemented in `msmodelslim/processor/quant/autoround.py`, and the core class is `AutoroundQuantProcessor`.
  1. **Initialization phase**:

     * Layer configuration initialization: Reads the quantization configuration and allocates the corresponding quantization configuration scheme to each network layer.
     * Parameter pre-allocation: Initializes the floating-point output, quantized output, and optimal parameters.
  2. **pre_run phase**:

     - Gradient freezing: Disables automatic gradient calculation at all network layers to prevent direct weight optimization during training.
  3. **preprocess phase** (performed in a layer-wise loop):

     * Baseline output collection: Performs floating-point forward propagation on the current layer and records the floating-point output as the optimization baseline.
     * Linear layer encapsulation: Encapsulates each linear layer and injects trainable scaling factors and rounding offset parameters.
     * Computational graph construction: Constructs a differentiable computational graph that includes quantization and dequantization operations, supporting gradient backpropagation.
  4. **process phase** (performed in a layer-wise loop):

     * Trainer initialization: Sets parameters such as the learning rate and number of iterations, and configures the SignSGD optimizer.
     * Input and output configuration: Uses the quantized output of the previous layer as the input of the current layer, and uses the difference between the floating-point output and the quantized output as the optimization objective.
     * Parameter optimization: Updates the scaling factor and rounding offset through multiple iterations to minimize the reconstruction error.
     * Convergence monitoring: Monitors the loss change in real time. When the convergence threshold is reached or the maximum number of iterations is reached, the optimization stops to obtain the optimal parameters.
  5. **postprocess phase** (performed in a layer-wise loop):

     * Parameter application: Applies the optimized quantization parameters to the requantization of the corresponding layer.
     * Decapsulation: Removes the encapsulation of the linear layer and restores the original network structure.
     * Forward propagation: Performs forward propagation on the quantized current layer and uses the result as the input of the next layer.
  6. **post_run phase**:

     * Cleanup: Removes the temporary attributes of all modules to complete the final cleanup of the quantization process.

## Application Requirements

- **Low-bit quantization**: This algorithm is suitable for 4-bit quantization in extremely low-bit quantization scenarios.
- **High precision**: This algorithm can maintain high model precision under low-bit conditions.
- **Computing resources**: This algorithm requires additional optimization, and the computing cost is higher than that of simple quantization methods.
- **Restrictions**:
  - It is applicable to quantization of linear layers in LLMs.
  - Sufficient calibration data or training iterations are required to optimize parameters.
  - **Low-bit quantization highly depends on a good outlier suppression algorithm. You are advised to use AutoRound together with outlier suppression methods such as [QuaRot](../outlier_suppression_algorithms/quarot.md) or [Iterative Smooth](../outlier_suppression_algorithms/iterative_smooth.md). It is not recommended that you use AutoRound independently, especially for beginners who lack experience in quantization tuning. Otherwise, the model accuracy may severely deteriorate, the dialog output may be abnormal, or other unexpected behaviors may occur. You shall be liable for the risks arising therefrom.**

## Function Description

### Ascend AI Processor Support {#Hardware product support}

| Product Series| Supported|
|---------|------|
| Atlas A3 training products/Atlas A3 inference products| ✓ |
| Atlas A2 training products/Atlas 800I A2 inference products| ✓ |
| Atlas inference products| ✗ |

**Note: The algorithm implementation includes the training process, which has certain requirements on the NPU memory. Only devices with NPU memory of at least 64 GB are supported.**

### YAML Configuration Example

The following is a YAML configuration example when the quantizer is used as a processor:

```yaml
# AutoRound supports hybrid quantization, that is, different quantization configurations can be used for different layers. The following uses W8A8 and W4A4 hybrid quantization as an example.
# W8A8 dynamic quantization configuration
default_w8a8_dynamic: &default_w8a8_dynamic
  weight:
    scope: "per_group" # Range of requantization
    dtype: "int8" # Data type of requantization
    symmetric: True # Whether to enable symmetric quantization
    method: "autoround" # Method of requantization: AutoRound algorithm, that is, requantization with parameter training
    ext:
      group_size: 256 # Quantization group size. Grouping is performed in the input_features dimension of the nn.Linear to be quantized. This value must be exactly divided by the input_features dimension.
      scale_dtype: "bfloat16" # Data type of the scaling factor
  act:
    scope: "per_token" # Range of activation quantization
    dtype: "int8" # Data type of activation quantization
    symmetric: True # Whether to enable symmetric quantization.
    method: "minmax" # Activation quantization method: MinMax algorithm.

# W4A4 dynamic quantization configuration template 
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
    - type: "autoround_quant" # Processor type. The value is fixed to `autoround_quant`.
      iters: 400 # Number of optimization iterations.
      enable_minmax_tuning: True # Whether to enable minmax tuning.
      enable_round_tuning: True # Whether to enable rounding tuning.
      strategies:
        # Strategy 1: W8A8 quantization is applied to all layers except the up_proj, gate_proj, and o_proj layers.
        - qconfig: *default_w8a8_dynamic
          exclude:
            - "*.up_proj"
            - "*.gate_proj"
            - "*.o_proj"
        # Strategy 2: W4A4 quantization is applied to the up_proj, gate_proj, and o_proj layers.
        - qconfig: *default_w4a4_dynamic
          include:
            - "*.up_proj"
            - "*.gate_proj"
            - "*.o_proj"

```

### YAML configuration fields

| Field| Description| Type| Description| Default Value|
|--------|------|------|------|--------|
| type | Processor type ID.| `string` | Fixed value, which is used to identify the AutoRound quantization processor.| `"autoround_quant"` |
| iters | Number of optimization iterations.| `int` | Number of iterations. The value must be greater than 0, which affects the optimization effect and computation time.| `10` |
| enable_minmax_tuning | Whether to enable minmax optimization| `bool` | Whether to enable minmax optimization. True indicates that minmax optimization is enabled, and False indicates that minmax optimization is disabled.| `True` |
| enable_round_tuning | Whether to enable rounding optimization| `bool` | Whether to enable rounding optimization. True indicates that rounding optimization is enabled, and False indicates that rounding optimization is disabled.| `True` |
| strategies | Quantization strategy configuration| `array[object]` | Quantization strategy, which can be int4 and int8 mixed precision quantization.| (See the detailed configuration below.) (#strategies-Quantization strategy configuration)|

#### strategies (Quantization strategy configuration) {#strategies-Quantization strategy configuration}

**Function**: Configures the quantization strategy for different layers. Mixed precision quantization is supported.

| Field| Description| Type| Description| Example Value|
|--------|------|------|------|--------|
| qconfig | Quantization configuration parameters| `object` | Includes detailed configurations of activation value quantization and weight requantization.| (Activation value configuration) (#qconfigact-Activation value quantization configuration) and (Weight requantization configuration) (#qconfigweight-Weight requantization configuration)|
| include | Included layers| `array[string]` | Layers to be quantized. Wildcard matching is supported.| `["*"]`, `["*self_attn*"]` |
| exclude | Excluded layers| `array[string]` | Wildcard matching is supported. This parameter has a higher priority than include.| `["*down_proj*"]` |

#### qconfig.act (Activation value quantization configuration) {#qconfigact-Activation value quantization configuration}

**Function**: Configures the quantization parameters of activation values.

| Parameter| Description| Option| Description| Default Value|
|--------|------|--------|------|--------|
| scope | Quantization range.| `"per_token"` | Independent parameters for each token (dynamic quantization). Currently, AutoRound supports only per_token.| `"per_token"` |
| dtype | Quantization data type| `"int8"`, `"int4"` | 8-bit/4-bit integer quantization| `"int8"` |
| symmetric | Symmetric quantization| `True` | Symmetric quantization. The zero point is 0. Activation quantization in AutoRound supports only symmetric quantization.| `True` |
| method | Quantization method| `"minmax"` | Activation quantization method: MinMax algorithm| `"minmax"` |

#### qconfig.weight (weight requantization configuration) {#qconfigweight-weight requantization configuration}

**Function**: Specifies the quantization parameters of the weight.

| Parameter| Description| Option| Description| Default Value|
|--------|------|--------|------|--------|
| scope | Quantization range| `"per_channel"`, `"per_group"` | per_channel: independent parameters for each channel<br>per_group: independent parameters for each group. AutoRound weight requantization does not support per_tensor.| `"per_group"` |
| dtype | Quantization data type| `"int8"`, `"int4"` | 8-bit/4-bit integer quantization| `"int8"` |
| symmetric | Symmetric quantization| `True`, `False` | True: symmetric quantization, with the zero point being 0<br>False: asymmetric quantization, with the zero point being adjustable.| `True` |
| method | Quantization Method| `"autoround"` | Weight requantization method: AutoRound algorithm, which includes weight requantization with parameter training.| `"autoround"` |
| ext | Extended configuration| `object` | Contains the configuration parameters specific to AutoRound.| (See the detailed configuration below.) (#ext-autoround extended configuration)|

#### ext (AutoRound extended configuration) {#ext-autoround extended configuration}

**Function**: Configures the parameters specific to the AutoRound algorithm.

| Parameter| Description| Type| Description| Example Value|
|--------|------|------|------|--------|
| group_size | Quantization group size| `int` | Size of the group to be quantized. It must be exactly divided by the input_features dimension of the nn.Linear layer to be quantized.| `256` |
| scale_dtype | Data type of the scaling factor| `string` | Data type of the scaling factor, which affects the accuracy and memory usage. Options: `"float16"`, `"float32"`, and `"bfloat16"`| `"bfloat16"` |

## Layer filtering mechanism

The layer filtering mechanism is used to specify which layers need to be quantized. The include and exclude modes are supported. For details about the filtering rules, matching modes, examples, and common layer name patterns, see "Layer Filtering Mechanism for Linear Quantization" (linear_quant.md#Layer filtering mechanism).

## Model adaptation

### APIs and Data Structures

```python
# Quantization policy configuration class
class QuantStrategyConfig(BaseModel):
    qconfig: LinearQConfig = Field(description="Quantization configuration")
    include: List[str] = Field(default_factory=lambda: ["*"], description="Names of included modules")
    exclude: List[str] = Field(default_factory=list, description="Names of excluded modules.")

# Configurations of the AutoroundProcess processor
class AutoroundProcessorConfig(AutoProcessorConfig):
    type: Literal["autoround_quant"] = Field(default="autoround_quant", description="Processor type ID.")
    iters: int = Field(default=10, gt=0, description="Number of iterations. Must be greater than 0.")
    enable_minmax_tuning: bool = Field(default=True, description="Whether to enable minmax tuning.")
    enable_round_tuning: bool = Field(default=True, description="Whether to enable rounding tuning.")
    strategies: List[QuantStrategyConfig] = Field(default_factory=list, description="Quantization strategy configuration list.")

# Autoround processor
class AutoroundQuantProcessor(AutoSessionProcessor):
    def __init__(self, model, config, adapter): ...

    def pre_run(self): ...
  
    def preprocess(self, request): ...

    def process(self, request): ...
  
    def postprocess(self, request): ...

    def post_run(self): ...

```

### Adaptation Procedure

- **Prerequisites**:

  - Model structure: Linear layers (2D weight tensors) are supported.
  - Quantization configuration: Parameters such as the data type, quantization range, symmetry, and quantization granularity must be specified.
  - Hardware environment: The optimization process requires additional memory to store intermediate variables and gradient information. For details about the supported hardware product series, see "Supported Hardware Products".

- **Procedure**:

  1. Define the quantization strategy in the configuration file. Different quantization strategies can be used for different layers.
  2. In the configuration file, use `"autoround_quant"` to specify the autoround processor and set related parameters.
  3. To use a custom calibration dataset, you can add the dataset by referring to `msmodelslim/lab_calib` and specify the dataset name in the configuration file.

## FAQ

### 1. Optimization does not converge

- **Symptom**: During the optimization, the gap between the floating-point result and the quantized result fluctuates greatly or does not converge.
- **Solution**: Adjust the learning rate or increase the number of iterations.

### 2. The accuracy drops significantly

- **Symptom**: The accuracy of the quantized model drops more than expected.
- **Solution**: Increase the number of optimization steps, adjust the quantization configuration, reduce the number of layers that use `w4a4` quantization, or use more and better calibration data.

### 3. Incorrect group_size configuration

- **Symptom**: A shape-related exception is thrown during quantization, for example, "shape '[-1, 257]' is invalid for input of size 512".
- **Cause**: The `group_size` parameter must be exactly divided by the `input_features` dimension of the `nn.Linear` layer to be quantized. Otherwise, group-wise quantization fails.
- **Solution:**
  - Check the `input_features` dimension of each layer in the model and ensure that the `group_size` can be exactly divided by the dimension.
  - Common `input_features` dimensions include 4096, 8192, and 11008.
  - The recommended `group_size` values are 128, 256, and 512, which can be exactly divided by the `input_features` of most layers.

### 4. Layer matching alarm

The mechanism for handling the layer matching alarm is the same as that of LinearQuantProcess. If the `include/exclude` mode does not match any layer, the tool will report an alarm. For details about common matching failure causes and troubleshooting procedures, see [LinearQuantProcess Layer Matching Alarm](linear_quant.md#Layer Matching Alarm).
