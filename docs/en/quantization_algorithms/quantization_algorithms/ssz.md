# SSZ: Weight Requantization Algorithm

## Overview

- **Problem**: Traditional quantization methods (such as MinMax) have large quantization errors when the weight distribution is uneven, affecting the model accuracy.
- **Objective**: The optimal scale and offset are searched iteratively to minimize the quantization error and improve the accuracy of the quantized model.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide (see../../getting_started/install_guide.md).

## Principles and Implementation

### Principle

The SSZ algorithm is based on the following core ideas:

1. **Iterative optimization**: Quantization parameters are optimized step by step through multiple iterations.
2. **Least squares method**: The optimal scale and offset are calculated using the least squares method.
3. **Greed update**: Only the parameters that can reduce the quantization error are retained.
4. **Convergence determination**: Convergence is determined by the relative and absolute error changes.

Algorithm process:
```
1. Use the MinMax observer to initialize the quantization parameters scale and offset.
2. Calculate the optimal scale and offset using the least squares method.
3. Compare the quantization errors of the new and old parameters and retain the better parameters.
4. Repeat steps 2 and 3 until the algorithm converges or the maximum number of iterations is reached, and obtain the final quantization parameters.
```

### Implementation

- The algorithm is implemented in `msmodelslim/core/quantizer/impl/ssz.py`. The core function is `ssz_calculate_qparam`.
#### 1. Initialization phase
    - Use the MinMax observer to calculate the statistics (minimum and maximum values) of the weights.
    - Calculate the initial quantization parameters (scale and offset) based on the statistics.
#### 2. Iterative optimization phase
    - Symmetric quantization: The offset is fixed at 0, and only the scale is optimized.
    - Asymmetric quantization: Both the scale and offset are optimized.
    - Calculate the optimal parameters using the least squares method.
    - Greed update policy: Only the parameters that can reduce the quantization error are retained.
#### 3. Convergence determination
    - Relative error change: `(best_mse - current_mse) / best_mse < threshold`.
    - Absolute error change: `|best_mse - current_mse| < threshold`.
    - Exit in advance when all channels meet the convergence conditions.

## Application Requirements

- **High precision**: This algorithm is applicable to model quantization scenarios that require high precision.
- **Uneven weight distribution**: This algorithm is especially suitable for linear layers with uneven weight distribution.
- **Computing cost**: The SSZ algorithm requires multiple iterations, which may result in high computing costs in some scenarios.
- **Initialization dependency**: The MinMax observer is required to calculate the initial quantization parameters.
- **Restrictions**:
    - Currently, per-channel symmetric quantization is supported in int8 and int4 scenarios.
    - Per-channel asymmetric quantization in the int4 scenario is not supported (to be supported in later versions).
    - The per-tensor and per-group quantization granularities are not supported (to be supported in later versions).
    - The weight must be a 2D tensor.

## Function Description

As a quantizer:

```python
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantizer.impl.ssz import WeightPerChannelSsz

# Creates an SSZ quantization configuration.
config = QConfig(
    dtype="int8", # Quantization data type
    scope="per_channel", # Quantization scope: per_channel
    method="ssz", # Quantization method: ssz
    symmetric=true # Symmetric quantization
)

# Creates a quantizer.
quantizer = WeightPerChannelSsz(config)
```

### YAML Configuration Example

```yaml
spec:
  process:
    - type: "linear_quant" 
      qconfig:
        weight:
          scope: "per_channel"
          dtype: "int8" 
          symmetric: true
          method: "ssz"
```

### YAML configuration parameters

| Parameter| Description| Option| Description| Default Value|
|--------|------|--------|------|--------|
| scope | Quantization scope| `"per_tensor"`, `"per_channel"` | per_tensor: The entire tensor uses the same parameters.<br>per_channel: Each channel uses independent parameters.| `"per_channel"` |
| dtype | Quantization data type.| `"int8"`, `"int4"` | 8-bit/4-bit integer quantization| `"int8"` |
| symmetric | Symmetric quantization| `true`, `false` | true: symmetric quantization, with zero point being 0<br>false: asymmetric quantization, with zero point adjustable| `true` |
| method | Quantization method| `"ssz"` | ssz: ssz requantization| `"ssz"` |


## Model adaptation

### APIs and data structures

```python
# SSZ quantizer class
class WeightPerChannelSsz(AutoWeightQuantizer):
    def __init__(self, config: QConfig): ...
    
    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor: ...
    
    def init_weight(self, weight: QStorage, bias: Optional[torch.Tensor] = None) -> None: ...
    
    def get_q_storage(self) -> QStorage: ...
    
    def get_q_param(self) -> QParam: ...

# Core algorithm functions
def ssz_calculate_qparam(weight: QStorage, q_param: QParam) -> QParam: ...
```

### Adaptation Procedure

- **Prerequisites**:
    - The weight must be a 2D tensor (such as the weight of a linear layer).
    - The correct quantization configuration (dtype, scope, method, and symmetric) must be provided.
- **Procedure**:
    1. Create an SSZ quantization configuration: Specify the quantization data type, range, method, and symmetry.
    2. Create a quantizer instance: Initialize WeightPerChannelSsz using the configuration.
    3. Initialize the weight: Call the init_weight method to set the weight to be quantized.
    4. Perform quantization: Call the forward method to perform quantization.
    5. Obtain the result: Call get_q_storage and get_q_param to obtain the quantization result.

### Complete Examples

```python
import torch
from msmodelslim.core.quantizer.base import QConfig, AutoWeightQuantizer
from msmodelslim.ir.qal.qbase import QStorage, QDType

# 1. Create a configuration.
config = QConfig(
    dtype="int8",
    scope="per_channel", 
    method="ssz",
    symmetric=True
)

# 2. Create a quantizer.
quantizer = AutoWeightQuantizer.from_config(config)

# 3. Prepare weight data.
weight_tensor = torch.randn(256, 512)
weight_storage = QStorage(QDType.FLOAT, weight_tensor)

# 4. Initialize weights.
quantizer.init_weight(weight_storage)

# 5. Perform quantization.
dequantized_weight = quantizer.forward()

# 6. Obtain the quantization result.
q_storage = quantizer.get_q_storage()
q_param = quantizer.get_q_param()

print(f"Original weight shape: {weight_tensor.shape}")
print(f"Weight shape after quantization: {q_storage.value.shape}")
print(f"Quantization parameters: {q_param}")
```

## Algorithm Parameters

The SSZ algorithm uses the following parameters (which can be modified by modifying the source code in `msmodelslim/quant/quantizer/impl/ssz.py`):

```python
SCALE_SEARCH_ITER_NUM = 20 # Maximum number of iterations
SCALE_SEARCH_CONVERGE_THRESHOLD = 1e-10 # Convergence threshold.
SCALE_SEARCH_MIN_SCALE = 1e-5 # Minimum scaling factor
```

## Quantization configuration parameter

```python
QConfig(
    dtype="int8", # Quantization data type: int8
    scope="per_channel", # Quantization scope: per_channel (each channel is quantized independently)
    method="ssz", # Quantization method: ssz
    symmetric=True # Symmetric quantization: True indicates symmetric quantization, and False indicates asymmetric quantization.
)
```

## FAQ
### 1. Incorrect weight dimension
**Symptom**: The input weight dimension is incorrect. As a result, quantization fails. 
**Solution**: Check whether the weight dimension is correct and ensure that the weight is a 2D tensor.

### 2. Incorrect quantization configuration
**Symptom**: The quantization configuration is incorrect. As a result, quantization fails. 
**Solution**: Check whether the dtype, scope, method, and symmetric parameters are correctly set.

### 3. Incorrect initialization sequence
**Symptom**: The initialization sequence is incorrect. As a result, quantization fails. 
**Solution**: Call init_weight before calling forward.

### 4. Convergence problem
**Symptom**: If the algorithm does not converge, you can adjust the SCALE_SEARCH_CONVERGE_THRESHOLD parameter. 
**Solution**: Adjust the SCALE_SEARCH_CONVERGE_THRESHOLD parameter.
