# Histogram: Quantization Algorithm for Activation Values

## Overview

- **Source**: The implementation is modified from PyTorch.
- **Problem**: The traditional MinMax quantizer is sensitive to outliers. As a result, the quantization range is too large, the effective bit usage is low, and the quantization accuracy drops sharply.
- **Objective**: By analyzing the histogram distribution of activation values, the optimal clipping range is automatically searched for, outliers are filtered out, and the quantization accuracy and model performance are improved.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide (see../../getting_started/install_guide.md).

## Principles and Implementation

### Principle

The core idea of the histogram activation quantization algorithm is to automatically search for the optimal clipping range (clip_min, clip_max) by analyzing the distribution histogram of the input tensor, to avoid an excessively large quantization range.

### Implementation

- The algorithm is implemented in `msmodelslim/core/quantizer/impl/histogram.py` and `msmodelslim/core/observer/histogram.py`. The processing procedure consists of four steps.

1. **Histogram statistics**:
   - The value range of the input tensor is divided into a fixed number of bins (2048 by default).
   - The frequency of each value in each bin is counted to construct a distribution histogram.
   - Upsampling (upsample_rate=16) is supported to reduce quantization errors.

2. **Clipping range search**:
   - The clipping range is gradually adjusted by moving a fixed percentile (stepsize=1e-5) each time.
   - The quality of the candidate range is evaluated by calculating the quantization error. The search stops when the quantization error does not decrease or the range is out of bounds.

3. **Quantization error measurement**:
   - **L2 norm error**: default quantization error, which is calculated based on the L2 norm difference between the distributions before and after quantization.
   - **KL divergence error**: calculates the KL divergence between the distributions before and after quantization. Currently, the accuracy and performance of this method are lower than those of the L2 norm method. When the one-click quantization YAML configuration is used, there is no entry for this method.

4. **Quantization parameter calculation**:
   - The scale and zero_point are calculated and saved using the upper and lower bounds of the optimal clipping range as the max/min values.
   - Perform the fake-quantization operation and return the quantized tensor.

## Function Description

### Usage Description

As a quantizer, it supports int8 symmetric and asymmetric quantization at the per-tensor granularity. It can be enabled by configuring the qconfig.act.method section in the one-click quantization YAML file. The following uses linear quantization of W8A8 as an example. It can also be adapted to other scenarios where activation value quantization is performed. For details, check whether AutoActQuantizer is used in the corresponding quantizer configuration.

```yaml
- type: "linear_quant" 
  qconfig:
   act:
     scope: "per_tensor" # Currently, only per_tensor is supported.
     dtype: "int8" # Currently, only int8 is supported.
     symmetric: false # Symmetric/asymmetric quantization is supported. The values are True and False, respectively.
     method: "histogram" # Set this parameter to histogram to enable histogram-based activation value quantization.
   weight:
     scope: "per_channel"
     dtype: "int8" 
     symmetric: true
     method: "minmax" # Histogram-based activation value requantization is not supported. Therefore, this parameter should not be set to histogram.
```

### YAML configuration example

```yaml
spec:
  process:
  - type: "linear_quant" 
    qconfig:
      act:
        scope: "per_tensor" # Currently, only per_tensor is supported.
        dtype: "int8" # Currently, only int8 is supported.
        symmetric: false # Symmetric/asymmetric quantization is supported. The values are True and False, respectively.
        method: "histogram" # Set this parameter to histogram to enable histogram-based activation value quantization.
      weight:
        scope: "per_channel"
        dtype: "int8" 
        symmetric: true
        method: "minmax" # Histogram-based activation value requantization is not supported. Therefore, this parameter should not be set to histogram.
```

### YAML configuration parameters

| Parameter| Description| Option| Description| Default Value|
|--------|------|--------|------|--------|
| scope | Quantization scope| `"per_tensor"`, `"per_token"` | per_tensor: The entire tensor uses the same parameters.<br>per_token: Each token uses independent parameters (dynamic quantization).| `"per_tensor"` |
| dtype | Quantization data type| `"int8"`, `"int4"` | 8-bit/4-bit integer quantization| `"int8"` |
| symmetric | Symmetric quantization| `true`, `false` | true: symmetric quantization, with zero point being 0<br>false: asymmetric quantization, with zero point being adjustable| `false` |
| method | Quantization method| `"histogram"` | histogram: histogram-based quantization| `"histogram"` |

## Core components

### Histogram observer (HistogramObserver)

```python
class HistogramObserver(TorchHistogramObserver):
    def __init__(self, config: HistogramObserverConfig):
        super().__init__(qscheme=torch.per_tensor_affine)
        self.config = config
        self.clip_min = None
        self.clip_max = None   
        self.upsample_rate = 16 # Upsampling rate, reducing quantization errors
```

#### Core method implementation

1. **Forward method**:
   ```python
   # Inherits the forward method from TorchHistogramObserver.
   # Updates histogram statistics.
   # It is called in the update method.
   ```

2. **Update method**:
   ```python
   def update(self, x: torch.Tensor, sync: bool = False, group: Optional[dist.ProcessGroup] = None):
       """
       Updates the histogram, searches for the clipping values, and saves the optimal quantization clipping values.
       
       The main steps are as follows:
       1. Input verification: Check the tensor validity and filter out NaN and infinite values.
       2. Histogram update: Call the forward method of the parent class to update the histogram statistics.
       3. Parameter search: Perform nonlinear parameter search to find the optimal clipping interval.

       Args:
            x: input tensor
            sync: whether to synchronize
            group: process group  

       Returns:
            None
       """
   ```

3. **Implementation of the internal search method**:

   **L2 norm search**:
   ```python
   def _compute_l2_error(self, start_bin: int, end_bin: int):
       """
       Calculating the L2 norm error before and after quantization
       
       Algorithm principles:
       1. Calculate the target bin width.
       2. Calculate the mapping from the source bin to the target bin.
       3. Decompose the error into three parts: start, middle, and end.
       4. Use the _get_norm method (explicitly calculate the integral) to calculate the L2 norm error of each part.
       """
   ```

   **KL divergence search**:
   ```python
   def _compute_kl_error(self, start_bin: int, end_bin: int):
       """
       Calculating the KL divergence before and after quantization
       
       Algorithm principles:
       1. Calculate the real distribution p_i.
       2. Calculate the distribution q_i after quantization.
       3. Calculate the KL divergence: KL = sum(p_i * log(p_i / q_i))
       """
   ```

4. **Non-linear parameter search**:
   ```python
   def _non_linear_param_search(self) -> tuple[torch.Tensor, torch.Tensor]:
       """
       Use the binary search strategy to find the optimal clipping interval.
       
       Search strategy:
       1. Initialization: alpha = 0.0 (lower bound), beta = 1.0 (upper bound)
       2. Iterative search: Move a fixed percentile each time (stepsize = 1e-5).
       3. Boundary adjustment: Determine whether to move the left or right boundary based on the step size. Select the side with a longer single move (i.e., sparser distribution).
       4. Early stopping condition: Stop when the quantization error does not improve or the boundary is out of range.
       5. Return the result: The clipping value corresponding to the optimal start_bin and end_bin.
       """
   ```

### Histogram quantizer (ActPerTensorHistogram)

```python
class ActPerTensorHistogram(AutoActQuantizer):
    def __init__(self, config: QConfig):
        super().__init__()
        self.config = config
        histogram_config = HistogramObserverConfig(symmetric=config.symmetric)
        self.histogram_observer = HistogramObserver(histogram_config)
        self.q_param: Optional[QParam] = None
```

#### Core Method

1. **forward method**:
   ```python
   def forward(self, x: torch.Tensor) -> torch.Tensor:
       """
       Forward propagation method, which performs quantization computation.
       """
       # Updates the histogram observer to collect statistics on the distribution of the input tensor.
       self.histogram_observer.update(x)
       # Obtains the optimal clipping value based on histogram statistics.
       # clip_min: minimum clipping value; clip_max: maximum clipping value
       clip_min, clip_max = self.histogram_observer.get_clip_bounds()
       # Calculates the quantization parameters based on the clipping values.
       self.q_param = calculate_qparam(
           min_val=clip_min, # Minimum clipping value
           max_val=clip_max, # Maximum clipping value
           q_dtype=QDType(self.config.dtype),
           q_scope=QScope(self.config.scope),
           symmetric=self.config.symmetric,
       )
       # Performs fake-quantization.
       return fake_quantize(QStorage(dtype=QDType.FLOAT, value=x), self.q_param).value.clamp(clip_min, clip_max)
   ```

2. **Quantization parameter management**:
   ```python
   def get_q_param(self) -> QParam:
       """
       Obtains the computed quantization parameters.
       """
       if self.q_param is None:
          raise SpecError(
                  "No q_param was set",
                  action="Please call forward first"
              )
       return self.q_param
   ```

## Configuration parameter

### HistogramObserverConfig
Currently, the parameters are configured by the quantizer, and you do not need to adjust them.
```python
class HistogramObserverConfig(BaseModel):
    symmetric: bool = False # Symmetric quantization
    search_method: SearchMethod = SearchMethod.L2_NORM # Search method
    dtype: QDType = QDType.INT8 # Quantization data type.
    scope: QScope = QScope.PER_TENSOR # Quantization scope
```

### Search method enumeration

```python
class SearchMethod(str, Enum):
    L2_NORM = "l2_norm" # L2 norm search
    KL_DIVERGENCE = "kl_divergence" # KL divergence search
```

## FAQ

### 1. A configuration error occurs.

**Symptom**: The log contains the message "ValidationError".

**Possible causes**:
- In scenarios where activation value quantization is supported, the histogram method is incorrectly configured for the weight.
- In scenarios where activation value quantization is supported, a configuration that is not supported by the histogram method is selected, for example, int4 quantization.
- The histogram method is configured in scenarios where activation value quantization is not supported.

**Solution:**
- Check whether the YAML file is incorrectly configured.
```yaml
- type: "linear_quant" 
  qconfig:
   act:
     scope: "per_tensor" # Currently, only per_tensor is supported.
     dtype: "int8" # Currently, only int8 is supported.
     symmetric: False # Supports symmetric and asymmetric quantization. The values are True and False, respectively.
     method: "histogram" # Set this parameter to "histogram" to enable histogram-based activation value quantization.
   weight:
     scope: "per_channel"
     dtype: "int8" 
     symmetric: True
     method: "minmax" # Histogram-based requantization is not supported. Therefore, this parameter should not be set to "histogram".
```
- Check whether AutoActQuantizer exists during the initialization of the quantizer. You can view the name of the quantizer based on the value of -type in the qconfig in the YAML file, and check the corresponding code in `msmodelslim\core\quantizer`.
```python
class LinearQuantizer(nn.Module):

    @validate_call(config=dict(arbitrary_types_allowed=True))
    def __init__(self, config: LinearQConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        self.input_quantizer = AutoActQuantizer.from_config(config.act) # Activation quantization is supported.
        self.weight_quantizer = AutoWeightQuantizer.from_config(config.weight)
        self.weight: Optional[nn.Parameter] = None
        self.bias: Optional[nn.Parameter] = None
        self.q_weight: Optional[QStorage] = None
```
