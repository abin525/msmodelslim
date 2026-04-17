# MinMax: Description of the MinMax Quantization Algorithm

## Overview

- **Overview**: MinMax is the most basic and commonly used quantization algorithm. It determines the quantization range by collecting statistics on the minimum and maximum values in the tensor (weight or activation value), and then calculates the quantization scale and offset.
- **Core idea**: The original floating-point number range is linearly mapped to the target value range (for example, the range of INT8 [-128, 127] or FP8). This algorithm is simple and efficient, with extremely low computing overhead, making it the first choice for most common quantization scenarios.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide (../install_guide.md).

## Principles and Implementation

### Principle

The MinMax algorithm calculates the quantization parameters based on the following formulas:

1. **Range determination**:
   - $V_{min} = \min(X)$
   - $V_{max} = \max(X)$

2. **Scale calculation**:
   - Asymmetric quantization: $S = \frac{V_{max} - V_{min}}{Q_{max} - Q_{min}}$
   - Symmetric quantization: $S = \frac{\max(|V_{min}|, |V_{max}|)}{Q_{max}}$

3. **Offset calculation**:
   - Asymmetric quantization: $Z = Q_{min} - \text{round}(\frac{V_{min}}{S})$
   - Symmetric quantization: $Z = 0$

$Q_{max}$ and $Q_{min}$ are the maximum and minimum values of the target data type. For example, for INT8 symmetric quantization, $Q_{max}=127$; for FP8 floating-point quantization, $Q_{max}$ and $Q_{min}$ are the maximum and minimum values that can be represented by the format.

### Implementation

The algorithm is implemented in `msmodelslim/core/quantizer/impl/minmax.py`.

## Function Description

The MinMax algorithm is used in the `linear_quant` processor as follows:

```yaml
spec:
  process:
    - type: "linear_quant"
      qconfig:
        act:
          method: "minmax" # Use minmax for activations.
        weight:
          method: "minmax" # Use minmax for weights.
```

### Parameters

| Parameter| Description| Option| Description|
|--------|------|--------|------|
| method | Quantization method.| `"minmax"` | Using the MinMax algorithm|

## FAQ

### 1. Why does the accuracy of MinMax decrease significantly in low-bit scenarios (such as INT8 and INT4)?
The MinMax algorithm is very sensitive to outliers. If there are a few points with extremely large values in the tensor, MinMax will increase the overall quantization range to cover these points. As a result, the quantization accuracy of most normal values is lost. In low-bit or limited-bit-width floating-point quantization scenarios, you are advised to use the outlier suppression algorithm (such as SmoothQuant) or a more advanced quantization algorithm (such as SSZ).
