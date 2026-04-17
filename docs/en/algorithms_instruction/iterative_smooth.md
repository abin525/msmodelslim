# Iterative Smooth: Outlier Suppression Algorithm

## Overview

- **Overview**: Iterative Smooth is an algorithm used to suppress activation outliers during the quantization of large language models. This algorithm dynamically adjusts the scaling factors of weights and activations to effectively reduce quantization errors while maintaining model accuracy.
- **Core idea**: The core idea of the Iterative Smooth algorithm is to redistribute quantization errors between adjacent layers, making the distribution of activation values more uniform and reducing the impact of outliers on quantization accuracy.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../install_guide.md).

## Principles and Implementation

### Principle

The algorithm uses the following formula to calculate the smooth scaling factor:

```
scales = (A_scale**α / W_scale**(1-α)).clamp(min=scale_min)
```

Note that:
- `A_scale`: scaling factor of the activation value
- `W_scale`: scaling factor of the weight (the maximum value of each column)
- `α`: balance parameter, which controls the relative importance of activation and weight (default value: 0.9)
- `scale_min`: minimum value of the scaling factor (default value: 1e-5)

### Supported Subgraph Types

#### 1. NormLinearSubgraph (Normalization-Linear subgraph)

It is applicable to the structure that contains a normalization layer and multiple linear layers, for example:

```python
x = norm(x)
y = torch.cat([linear(x) for linear in linears], dim=-1)
```

**Solution:**
- Calculate the maximum column value of all linear layer weights as the weight scaling factor.
- Apply forward scaling to each linear layer.
- Apply backward scaling to the normalization layer (1/scales).

#### 2. LinearLinearSubgraph (Linear-Linear subgraph)

It is applicable to the structure with two consecutive linear layers:

```python
y = linear2(linear1(x))
```

**Solution:**
- Calculate the scaling factor based on the weights of linear2.
- Apply forward scaling to linear2.
- Apply backward scaling to linear1 (1/scales).

#### 3. OVSubgraph (Attention Output-Value subgraph)

It is applicable to the output projection and value projection in the attention mechanism:
- Supports multi-head attention (MHA).
- Supports multi-query attention (MQA).
- Supports group query attention (GQA).

**Solution:**
- Calculating the scaling factor based on the o_proj weight
- Applying forward scaling to o_proj
- Applying reverse scaling to v_proj (1/scales)

#### 4. UpDownSubgraph (up-down projection subgraph)

It is applicable to the MLP gating mechanism.

```python
y = down_proj(ReLU(gate_proj(x)) * up_proj(x))
```

**Solution:**
- Calculating the scaling factor based on the down_proj weight
- Applying forward scaling to down_proj
- Applying reverse scaling to up_proj (1/scales)

### Implementation

The algorithm is implemented in `msmodelslim/processor/anti_outlier/iter_smooth/processor.py`. The processing flow is divided into two phases:

#### 1) Preprocessing phase (preprocess)

**Subgraph discovery and construction:**
- The global subgraph information is obtained through `SubgraphProcessor` to identify four types of subgraphs: `norm-linear`, `linear-linear`, `ov` and `up-down`.
- Subgraphs are filtered based on the configured `include/exclude` mode.

**Statistics collection:**
- A forward hook is installed for the linear module in all subgraphs.
- The hook collects activation statistics in the `[batch, seq, hidden_dim]` dimension.
  - Maximum and minimum values of each channel
  - Absolute maximum value of each channel (used for smooth scaling calculation)
  - Channel offset (used for symmetric quantization)
- Statistics aggregation in the distributed training environment is supported.

#### 2) Postprocessing phase (postprocess)

**Subgraphs are processed by priority:**
- The default priority order is as follows: `up-down` (highest) → `ov` (high) → `norm-linear` (medium) → `linear-linear` (low).
- Each subgraph type invokes the corresponding smoothing method.

**Subgraph smoothing:**
- **Norm-Linear subgraph**: applies smoothing to the normalization layer and subsequent linear layers, and supports RMSNorm bias adjustment.
- **Linear-Linear subgraph**: applies smoothing to two linear layers and adjusts the weights and biases.
- **OV subgraph**: processes the connection between the output projection and value projection in the attention mechanism, and supports the QKV fusion mode.
- **Up-Down subgraph**: processes the MLP gating mechanism and applies smoothing to the upper and lower projection layers.

**Core of the smoothing algorithm:**
- Calculates the scaling factor of each channel based on the collected activation statistics.
- Uses the `iter_smooth` algorithm to iteratively smooth and optimize subgraphs.
- Supports configurable smoothing parameters: `alpha` (smoothing strength), `scale_min` (minimum scaling), and `symmetric` (symmetric quantization).

**Resource cleanup:**
- Clears all installed statistical hooks.
- Frees the memory for storing statistics.
- Restores the original model status.

## Application Requirements

- **Model architecture requirements**: The model must support the `IterSmoothInterface` API and correctly configure the subgraph mapping.
- **Module naming requirements**: The module name must be the same as the complete path returned by `named_modules()`.
- **Supported subgraph types**: Currently, four standard subgraph types are supported: `norm-linear`, `linear-linear`, `ov` and `up-down`.
- **Module attribute requirements**: The target module must exist and have the writable `weight` (and optional `bias`). Other custom modules are not supported.
- **Model structure assumptions**: The algorithm is designed based on the standard Transformer architecture. For non-standard structures, you need to carefully evaluate the applicability.


## Function Description
### Usage Description

Using as a processor

```yaml
- type: "iter_smooth" # This parameter is fixed to `iter_smooth`, which is used to specify the processor.
  alpha: 0.9 # Floating point number, > 0, default value: 0.9. It is a balance parameter that controls the relative importance of activation and weight.
  scale_min: 1e-5 # Floating point number, > 0, default value: 1e-5. It is the lower bound of the scaling factor to prevent numerical instability caused by excessively small values.
  symmetric: True # Boolean value. The default value is True, indicating whether to enable symmetry. The value True indicates symmetry, and the value False indicates asymmetry.
  enable_subgraph_type: # A string list, indicating the enabled subgraph types.
    - 'norm-linear'
    - 'linear-linear'
    - 'ov'
    - 'up-down'
  include: # Included layers. Wildcards are supported.
    - "*"
  exclude: # Excluded layers. Wildcards are supported.
    - "*self_attn*"
```

### YAML configuration example:

```yaml
spec:
  process:
    - type: "iter_smooth"
      alpha: 0.9 # Balance parameter, which controls the relative importance of activation and weight. The default value is 0.9.
      scale_min: 1e-5 # Minimum value of the scaling factor, which prevents numerical instability. The default value is 1e-5.
      symmetric: True # Whether to enable symmetric quantization. The default value is True.
      enable_subgraph_type: # Enabled subgraph types.
        - 'norm-linear'
        - 'linear-linear'
        - 'ov'
        - 'up-down'
      include: : ["*"] # Layers to be included. Wildcards are supported.
      exclude: ["*self_attn*"] # Excluded layers. Wildcards are supported.
```

### YAML configuration fields

| Field| Description     | Description|
|--------|---------|------|
| type | Processor type ID.| Fixed value, indicating that this is an iterative smoothing processor. The value is "iter_smooth".|
| alpha | Balance parameter.   | A floating point number greater than 0, which controls the relative importance of activation and weight. The default value is 0.9.|
| scale_min | Minimum value of the scaling factor.| A floating point number greater than 0, which prevents numerical instability. The default value is 1e-5.|
| symmetric | Symmetric quantization. | Boolean value. The value True indicates symmetric quantization, and the value False indicates asymmetric quantization. The default value is True.|
| enable_subgraph_type | Enabled subgraph types.| List of supported subgraph types, including "norm-linear", "linear-linear", "ov", and "up-down".|
| include | Included layers. | Wildcard matching is supported.|
| exclude | Excluded layers. | Wildcard matching is supported.|

## Model adaptation

### APIs and Data Structures

```python
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod

@dataclass
class MappingConfig:
    """Module mapping configuration"""
    source: str # Source module name, for example, "model.layers.0.input_layernorm".
    targets: List[str] # List of target module names, for example, ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"].

@dataclass
class FusionConfig:
    """Fusion configuration, supporting advanced functions such as QKV fusion."""
    fusion_type: str = "none" # Fusion type, such as none, qkv, and custom.
    num_attention_heads: Optional[int] = None # Number of attention heads.
    num_key_value_heads: Optional[int] = None # Number of key-value heads.
    custom_config: Optional[Dict[str, Any]] = None # Custom configuration.

@dataclass
class AdapterConfig:
    """Subgraph adapter configuration."""
    subgraph_type: str # Subgraph type: norm-linear, linear-linear, ov, or up-down.
    mapping: Optional[MappingConfig] = None # Module mapping.
    fusion: FusionConfig = field(default_factory=lambda: FusionConfig()) # Fusion configuration.

# Smooth algorithm adaptation interface for models
class IterSmoothInterface(ABC):
    @abstractmethod
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """
        Returns the configurations of all subgraphs that can be smoothed in the model.
        
        Returns:
            List[AdapterConfig]: Subgraph configuration list. Each configuration contains the following information:
                - subgraph_type: Subgraph type.
                - mapping: Mapping from the source module to the target module.
                - fusion: Fusion configuration (such as QKV fusion).
        """
        pass
```

### Adaptation Procedure

**Prerequisites:**
- The model needs to inherit the `IterSmoothInterface` interface.
- The module name must be the same as the complete path returned by `named_modules()`.
- Supported subgraph types: `norm-linear`, `linear-linear`, `ov` and `up-down`.
- The `subgraph_type` and `mapping` parameters in the configuration are mandatory.
- When `FusionConfig` is configured and `fusion_type` is set to qkv, num_attention_heads and num_key_value_heads must be specified.

**Procedure:**
1. **Inherited interface**: The model adapter inherits the `IterSmoothInterface` interface and implements the `get_adapter_config_for_subgraph()` method.
2. **Subgraph mapping configuration**: Configure the mapping relationships of four types of subgraphs for each layer.
   - **Norm-Linear subgraph**: mapping from the normalization layer to the subsequent linear layer
   - **OV subgraph**: mapping from the V projection to the O projection in the attention mechanism
   - **Up-Down subgraph**: mapping from the upper projection to the lower projection in the MLP gating mechanism
   - **Linear-Linear subgraph**: mapping between consecutive linear layers
3. **Module path**: Use the complete module path, for example, `model.layers.{i}.self_attn.q_proj`.

**Reference implementation**: For details, see the implementation of `Qwen3ModelAdapter` in `msmodelslim/model/qwen3/model_adapter.py`.

### Configuration Example

The following is a typical configuration example of the Transformer layer:

```python
def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
    adapter_config = []
    for layer_idx in range(self.config.num_hidden_layers):
        # 1. Norm-Linear mapping from the input layer to the QKV projection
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
        
        # 2. Norm-Linear mapping from the post-attention layer to the MLP projection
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
        
        # 3. OV mapping in the attention mechanism
        ov_config = AdapterConfig(
            subgraph_type="ov",
            mapping=MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.v_proj",
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]
            )
        )
        
        # 4. Up-Down mapping of the MLP gating mechanism
        up_down_config = AdapterConfig(
            subgraph_type="up-down",
            mapping=MappingConfig(
                source=f"model.layers.{layer_idx}.mlp.up_proj",
                targets=[f"model.layers.{layer_idx}.mlp.down_proj"]
            )
        )
        
        adapter_config.extend([norm_linear_config1, norm_linear_config2, ov_config, up_down_config])
    
    return adapter_config
```

## FAQ
### 1. Module name mismatch
**Symptom**: When `include/exclude` is not matched, the log indicates that the pattern is not matched. 
**Solution**: Check whether the complete module name is the same as the path returned by `named_modules()`.

### 2. Subgraph configuration error
**Symptom**: The configuration returned by `get_adapter_config_for_subgraph()` is incorrect. 
**Solution**: Check whether the `source` and `targets` fields in the configuration are correct.

### 3. The module does not exist.
**Symptom**: The module name specified in the configuration does not exist in the model. 
**Solution**: Use `model.named_modules()` to check whether the module exists.

### 4. Unsupported subgraph type
**Symptom**: The configured subgraph type is not supported. 
**Solution**: Ensure that the configured subgraph type is in the `ENABLE_SUBGRAPH_TYPES` list.

### 5. Mapping error
**Symptom**: The `source` and `targets` in `MappingConfig` point to an incorrect module. 
**Solution**: Check whether the `source` and `targets` in the `MappingConfig` file are pointing to the correct module.
