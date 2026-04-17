# SmoothQuant: Outlier Suppression Algorithm

## Overview

- **Source**: The SmoothQuant algorithm was proposed by MIT.
- **Overview**: SmoothQuant is an algorithm used to suppress activation outliers during the quantization of large language models. This algorithm achieves the "smoothing" of outliers in activation values into weights by scaling between the normalization layer and the linear layer, making the activation values easier to quantize.
- **Core idea**: The core idea of SmoothQuant is to use mathematical equivalence transformation to divide the activation value by a smoothing factor and multiply the weight by the same factor. This ensures that the distribution of activation values is more uniform without changing the model output, thereby reducing the impact of outliers on quantization accuracy.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../../getting_started/install_guide.md).

## Principles and Implementation

### Principle

The SmoothQuant algorithm is based on the following mathematical equivalence transformation:

```text
Y = XW = (X · diag(s)^(-1)) · (diag(s) · W) = X̂ · Ŵ
```

Where:

- `X`: activation value
- `W`: weight
- `s`: smoothing scaling factor
- `X̂ = X · diag(s)^(-1)`: smoothed activation value
- `Ŵ = diag(s) · W`: smoothed weight

The formula for calculating the smoothing scaling factor is as follows:

```text
scales = (A_scale**α / W_scale**(1-α)).clamp(min=1e-5)
```

Where:

- `A_scale`: maximum absolute value of each activation value channel
- `W_scale`: maximum absolute value of each weight column
- `α`: balance parameter, which controls the relative importance of activation and weight (default value: 0.5)
- `1e-5`: minimum value of the scaling factor, which prevents numerical instability

### Supported Subgraph Types

SmoothQuant supports only the NormLinearSubgraph type.

#### NormLinearSubgraph

It is applicable to the structure containing a normalization layer and multiple linear layers, for example:

```python
x = norm(x)
y = torch.cat([linear(x) for linear in linears], dim=-1)
```

**Solution:**

- Calculate the maximum column value of all linear layer weights as the weight scaling factor.
- Perform forward scaling on each linear layer (weight multiplied by the scaling factor).
- Perform backward scaling on the normalization layer (weight divided by the scaling factor).
- If asymmetric quantization is enabled, the offset is also calculated and applied.

### Implementation

The algorithm is implemented in `msmodelslim/processor/anti_outlier/smooth_quant/`. The processing procedure is divided into two phases:

#### 1) Preprocessing phase (preprocess)

**Subgraph discovery and construction:**

- The subgraph information is obtained through the `get_adapter_config_for_subgraph()` function of the model adapter.
- Only subgraphs of the `norm-linear` type are processed. Other types are automatically filtered out.
- Subgraphs are filtered based on the configured `include/exclude` mode.

**Normalization layer replacement:**

- The original RMSNorm module is replaced with the RMSNormBias module that supports offsets (to correctly handle offsets in asymmetric quantization mode).

**Statistics collection:**

- A forward hook is installed for the linear module in all subgraphs.
- The hook collects activation statistics in the `[batch, seq, hidden_dim]` dimension.
  - The absolute maximum value of each channel (used for smooth scaling calculation)
  - Channel offset (used for asymmetric quantization)

#### 2) Postprocessing phase (postprocess)

**Subgraph smoothing:**

- Traverse all `norm-linear` subgraphs and apply the smoothing algorithm to them in sequence.
- Calculate the smooth scaling factor based on the collected activation statistics and weight information.
- Apply backward/forward scaling to the normalization layer and linear layer respectively.

**Core of the smoothing algorithm:**

- Use the `smooth_quant` algorithm to smooth the subgraphs.
- The following configurable smoothing parameters are supported: `alpha` (smoothing strength) and `symmetric` (symmetric quantization).
- The lower bound of the scaling factor is fixed at `1e-5`.

**Resource cleanup:**

- Clears all installed statistical hooks.
- Frees the memory for storing statistics.
- Restores the original model status.

## Application Requirements

- **Model architecture**: The model must support the `SmoothQuantInterface` API and correctly configure the subgraph mapping.
- **Module naming**: The module name must be the same as the complete path returned by `named_modules()`.
- **Supported subgraph types**: SmoothQuant supports only the `norm-linear` subgraph type.
- **Module attribute**: The target module must exist and have the writable `weight` (and optional `bias`).
- **Model structure**: The algorithm is designed based on the standard Transformer architecture. For non-standard structures, you need to carefully evaluate the applicability.

## Function Description

### Usage Description

As a processor

```yaml
- type: "smooth_quant" # This parameter is fixed to smooth_quant, which is used to specify the processor.
  alpha: 0.5 # A floating-point number ranging from 0 to 1. The default value is 0.5, which is a balance parameter that controls the relative importance of activation and weight.
  symmetric: True # Boolean value. The default value is True, indicating whether to enable symmetric quantization. The value True indicates symmetric quantization, and the value False indicates asymmetric quantization.
  include: # A string list, which is the matching mode of layers to be smoothed (full path, supporting the wildcard character `*`). By default, all layers are included.
    - "*"
  exclude: # A string list, which is the matching mode of layers to be excluded from smoothing (full path, supporting the wildcard character `*`). By default, this parameter is left empty.
    - "*self_attn*"
```

**Note**: SmoothQuant supports only the `norm-linear` subgraph type and does not support other subgraph types (such as `ov`, `up-down`, and `linear-linear`). Therefore, the `enable_subgraph_type` field cannot be specified.

### YAML configuration example

```yaml
spec:
  process:
    - type: "smooth_quant"
      alpha: 0.5 # Balance parameter, which controls the relative importance of activation and weight. The default value is 0.5.
      symmetric: True # Whether to enable symmetric quantization. The default value is True.
      include : ["*"] # layers to be included. Wildcard characters are supported.
      exclude: ["*self_attn*"] # Excluded layers. Wildcard characters are supported.
```

### YAML configuration fields

| Field| Description     | Description|
|--------|---------|------|
| type | Processor type ID| Fixed value "smooth_quant", which is used to identify a SmoothQuant processor.|
| alpha | Balance parameter   | A floating point number ranging from 0 to 1, which controls the relative importance of activation and weight. The default value is 0.5.|
| symmetric | Symmetric quantization | Boolean value. The value True indicates symmetric quantization, and the value False indicates asymmetric quantization. The default value is True.|
| include | Included layers | A string list, which supports wildcard matching. The default value is ["*"], indicating all layers.|
| exclude | Excluded layers | A string list, which supports wildcard matching. The default value is empty.|

## Model adaptation

### APIs and Data Structures

```python
from dataclasses import dataclass, field
from typing import List, Optional
from abc import ABC, abstractmethod

@dataclass
class MappingConfig:
    """Module mapping configuration"""
    source: str # Source module name, for example, "model.layers.0.input_layernorm".
    targets: List[str] # List of target module names, for example, ["model.layers.0.self_attn.q_proj", ...].

@dataclass
class AdapterConfig:
    """Subgraph adapter configuration"""
    subgraph_type: str # Subgraph type. SmoothQuant supports only "norm-linear".
    mapping: Optional[MappingConfig] = None # Module mapping.

# API for adapting the model to the SmoothQuant algorithm
class SmoothQuantInterface(ABC):
    @abstractmethod
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """
        Returns the configurations of all subgraphs that can be processed by SmoothQuant in the model.
        
        Returns:
            List[AdapterConfig]: Subgraph configuration list. Each configuration contains the following information:
                - subgraph_type: Subgraph type (which should be "norm-linear").
                - mapping: Mapping from the source module to the target module.
        """
        pass
```

### Adaptation Procedure

**Prerequisites:**

- The model needs to inherit the `SmoothQuantInterface` API.
- The module name must be the same as the full path returned by `named_modules()`.
- SmoothQuant supports only the `norm-linear` subgraph type.
- The `subgraph_type` and `mapping` parameters in the configuration are mandatory.

**Procedure:**

1. **Inherited API**: The model adapter inherits the `SmoothQuantInterface` API and implements the `get_adapter_config_for_subgraph()` method.
2. **Configure subgraph mapping**: Configure the norm-linear subgraph mapping for each layer.
3. **Specify the module path**: Use the complete module path, for example, `model.layers.{i}.input_layernorm`.

**Reference implementation**: For details, see the implementation of `Qwen3ModelAdapter` in `msmodelslim/model/qwen3/model_adapter.py`.

### Configuration Example

The following is a typical configuration example of the Transformer layer:

```python
def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
    adapter_config = []
    for layer_idx in range(self.config.num_hidden_layers):
        # 1. norm-linear mapping from the input layer to the QKV projection
        norm_linear_config1 = AdapterConfig(
            subgraph_type="norm-linear",
            mapping=MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj", 
                    f"model.layers.{layer_idx}.self_attn.v_proj"
                ]
            )
        )
        
        # 2. norm-linear mapping from the post-attention layer to the MLP projection
        norm_linear_config2 = AdapterConfig(
            subgraph_type="norm-linear",
            mapping=MappingConfig(
                source=f"model.layers.{layer_idx}.post_attention_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.mlp.gate_proj",
                    f"model.layers.{layer_idx}.mlp.up_proj"
                ]
            )
        )
        
        adapter_config.extend([norm_linear_config1, norm_linear_config2])
    
    return adapter_config
```

## FAQ

### 1. Module name mismatch

**Symptom**: When `include/exclude` is not hit, the log indicates that the pattern is not matched. 
**Solution**: Check whether the complete module name is the same as the path returned by `named_modules()`.

### 2. Subgraph configuration error

**Symptom**: The configuration returned by `get_adapter_config_for_subgraph()` is incorrect. 
**Solution**: Check whether the `source` and `targets` fields in the configuration are correct.

### 3. The module does not exist.

**Symptom**: The module name specified in the configuration does not exist in the model. 
**Solution**: Use `model.named_modules()` to check whether the module exists.

### 5. Mapping error

**Symptom**: The `source` and `targets` in `MappingConfig` point to an incorrect module. 
**Solution**: Check whether the `source` in `MappingConfig` is a normalization layer and whether the `targets` is the subsequent linear layer.
