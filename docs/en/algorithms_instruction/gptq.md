# GPTQ: Weight Requantization Algorithm

## Overview

- **Problem**: Traditional quantization methods (such as MinMax) have large quantization errors when the weight distribution is uneven, affecting the model accuracy.
- **Objective**: The column-wise optimization method is used to compensate for the quantization error in subsequent weights, thereby minimizing the quantization error and improving the accuracy of the quantized model.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../install_guide.md).

## Principles and Implementation

### Principle

The weights are quantized layer by layer and column by column. The unquantized weights are compensated based on the quantization error and the Hessian matrix of the activation value, so as to minimize the overall quantization error of the weights.

**Core idea**

1. **Layer-wise quantization**: Each layer of the model is quantized independently to avoid error accumulation.
2. **Error correction based on second-order information**: The Hessian matrix is used to evaluate the impact of requantization on the output, and the unquantized weights are dynamically adjusted to compensate for the error.
3. **Block-wise quantization**: The weights are divided into multiple blocks to reduce the computational complexity.
4. **Lazy batch update**: During the update of unquantized weights, the update is delayed and multiple updates are combined to reduce the computational overhead.

### Implementation

The algorithm is implemented in [`msmodelslim/core/quantizer/impl/gptq.py`](../../../msmodelslim/core/quantizer/impl/gptq.py).

- `per_channel` implementation class: `WeightPerChannelGPTQ`
- `per_group` implementation class: `WeightPerGroupGPTQ`

## Application Requirements

- **High-precision requirements**: This algorithm is applicable to model quantization scenarios that require high precision.
- **Computational cost**: The GPTQ algorithm needs to calculate the Hessian matrix of the activation value and perform matrix factorization, and quantizes weights column by column. As a result, the quantization speed is slow and the computational cost is high.
- **Restrictions**:
    - Currently, per-channel/per-group symmetric and asymmetric quantization in the int8 scenario is supported.
    - Currently, per-channel/per-group symmetric and asymmetric quantization in the int4 scenario is not supported (will be supported in the future).
    - The GPTQ algorithm depends on the model activation values. In the MoE model quantization scenario, the calibration dataset must cover all experts, which poses high requirements on the calibration dataset. Therefore, this algorithm is not recommended in this scenario.
    - The per_tensor quantization granularity is not supported currently.
    - The weight must be a 2D tensor.

## Function Description

### YAML configuration example

Example of per_channel quantization

```yaml
spec:
  process:
    - type: "linear_quant"
      qconfig:
        weight:
          scope: "per_channel" # Quantization scope
          dtype: "int8" # Quantization data type
          symmetric: true # Symmetric quantization
          method: "gptq" # Quantization algorithm: GPTQ
          ext: # (Optional) Extended parameters
            percdamp: 0.01 # (Optional) Damping coefficient. The default value is 0.01.
            block_size: 128 # (Optional) Block size. The default value is 128.
```

Example of per_group quantization

```yaml
spec:
  process:
    - type: "linear_quant"
      qconfig:
        weight:
          scope: "per_group" # Quantization scope
          dtype: "int8" # Quantization data type
          symmetric: true # Symmetric quantization
          method: "gptq" # Quantization algorithm: GPTQ
          ext: # (Optional) Extended parameters
            percdamp: 0.01 # (Optional) Damping coefficient. The default value is 0.01.
            block_size: 128 # (Optional) Block size. The default value is 128.
            group_size: 256 # (Optional) Group size. The default value is 256.
```

### Description of YAML configuration fields

| Parameter      | Description    | Option                           | Description                                           | Default Value                        |
|-----------|--------|--------------------------------|-----------------------------------------------|-----------------------------|
| scope     | Quantization scope  | `"per_channel"`, `"per_group"` | per_channel: independent parameters for each channel<br>per_group: independent parameters for each group| `"per_channel"`             |
| dtype     | Quantization data type| `"int8"`                       | 8-bit integer quantization                                       | `"int8"`                    |
| symmetric | Symmetric quantization or not.| `true`, `false`                | true: symmetric quantization, with zero point being 0<br>false: asymmetric quantization, with zero point being adjustable       | `true`                      |
| method    | Quantization method  | `"gptq"`                       | gptq: GPTQ requantization                               | `"gptq"`                    |
| ext       | Extended configuration  | `object`                       | Contains GPTQ-specific configuration parameters.                                | For details, see the **ext (GPTQ extended configuration)** section below.|

**ext (GPTQ extended configuration)**

**Function**: Configures parameters specific to the GPTQ algorithm.

| Parameter       | Description    | Type     | Description                                          | Example Value      |
|------------|--------|---------|----------------------------------------------|-----------|
| percdamp   | Damping coefficient  | `float` | percdamp is used to smooth gradient updates and reduce the impact of noise introduced by quantization on training.           | Default value: `0.01`|
| block_size | Iteration block size| `int`   | Size of group quantization, which must be exactly divided by the out_features dimension of the nn.Linear layer to be quantized.  | Default value: `128` |
| group_size | Quantization group size| `int`   | Size of group quantization, which must be exactly divided by the input_features dimension of the nn.Linear layer to be quantized.| Default value: `256` |

## Model adaptation

### APIs and Data Structures

```python
# GPTQ quantizer class.
class WeightPerChannelGPTQ(AutoWeightQuantizer):
    def __init__(self, config: QConfig): ...

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor: ...

    def init_weight(self, weight: QStorage, bias: Optional[torch.Tensor] = None) -> None: ...

    def get_q_storage(self) -> QStorage: ...

    def get_q_param(self) -> QParam: ...
```

### Adaptation Procedure

- **Prerequisites:**
    - The weight must be a 2D tensor (such as the weight of a linear layer).
    - The correct quantization configuration (dtype, scope, method, and symmetric) must be provided.
- **Procedure**:
    1. Create the GPTQ quantization configuration: Specify the quantization data type, range, method, and symmetry.
    2. Create a quantizer instance: Initialize WeightPerChannelGPTQ using the configuration.
    3. Initialize the weight: Call the init_weight method to set the weight to be quantized.
    4. Compute the Hessian matrix: Call the forward method to collect activation information and compute the Hessian matrix.
    5. Quantization result: Trigger requantization by calling get_q_storage and get_q_param, and return the quantized weight and quantization parameters.
