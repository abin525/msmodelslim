# Flex AWQ SSZ: Description of the Flexible Activation-aware Weight Requantization Smoothing Algorithm

## Overview

- **Overview**: The flexible activation-aware weight requantization smoothing algorithm (Flex AWQ SSZ) is used to suppress activation outliers during the quantization of large language models. This algorithm combines the ideas of activation-aware weight quantization (AWQ) and smooth scale zero (SSZ). It uses the actual quantizer to evaluate parameter effectiveness and automatically searches for the optimal alpha parameter, effectively reducing quantization errors while maintaining model accuracy. Unlike traditional smoothing algorithms, Flex AWQ SSZ uses the actual quantizer to evaluate parameters, which can more accurately reflect the actual effect after quantization.
- **Core idea**: The core idea of the Flex AWQ SSZ algorithm is to use the actual quantizer (LinearQuantizer) to evaluate the quantization error under different alpha parameters and automatically search for the optimal alpha parameter that minimizes the quantization error. The algorithm fixes beta to 0 and uses the mean value instead of the maximum value to calculate the activation value scale, thereby achieving a balance between accuracy and quantization efficiency in different quantization scenarios.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../../getting_started/install_guide.md).

## Principles and Implementation

### Principle

The Flex AWQ SSZ algorithm uses the following formula to calculate the smooth scaling factor:

```
scales = (A_scale**alpha / W_scale**beta).clamp(min=1e-5)
```

Where:
- `A_scale`: scaling factor of the activation value (calculated using the mean value: `mean(abs(act))`).
- `W_scale`: scaling factor of the weight (the maximum value in each column is used).
- `alpha`: coefficient of activation scaling, which controls the degree of influence of activation on the scaling factor (between 0 and 1). It can be automatically searched or manually configured.
- `beta`: coefficient of weight scaling, which is fixed at 0.

**Key features:**
1. **Actual quantizer evaluation**: Different from Flex Smooth Quant, Flex AWQ SSZ uses the actual quantizer (LinearQuantizer) to evaluate the quantization error under different alpha parameters, instead of simply simulating quantization.
2. **Activation scale calculation**: The mean value of the activation values is used instead of the maximum value to calculate the activation scale, which is more suitable for low-bit quantization scenarios.
3. **Fixed beta value 0**: The algorithm fixes the beta value to 0 to simplify the parameter search space and focus on the optimization of the alpha parameter.
4. **Automatic parameter search**: If the alpha parameter is not provided, the algorithm searches for the optimal alpha value in the range of [0.0, 1.0] with a step of 0.05, and selects the parameter that minimizes the quantization error (MSE).

**Alpha parameter search process**

1. **Initialization**: Create FlexAWQSSZAlphaBetaSearcher and use the configured qconfig.
2. **Grid search**: Traverse the alpha values in the range of [0.0, 1.0] with a step of 0.05.
3. **Quantization error evaluation**: For each alpha value:
   - Calculate the scaling factor: `scale = max(abs(act)) ** alpha`
   - Apply scaling: `scaled_act = act / scale`, `scaled_weight = weight * scale`
   - Create and deploy the actual quantizer (LinearQuantizer).
   - Calculate the normalized MSE error between the quantized result and the floating-point result.
4. **Select the optimal parameter**: Select the alpha value that minimizes the MSE error.

### Supported Subgraph Types

The Flex AWQ SSZ algorithm supports the same four standard subgraph types as Flex Smooth Quant:

#### 1. NormLinearSubgraph

It is applicable to the structure that contains a normalization layer and multiple linear layers, for example:

```python
x = norm(x)
y = torch.cat([linear(x) for linear in linears], dim=-1)
```

**Solution:**
- Calculate the maximum column value of all linear layer weights as the weight scaling factor.
- Use the mean value of the activation values to calculate the activation scaling factor.
- Apply forward scaling to each linear layer.
- Apply reverse scaling (1/scales) to the normalization layer.

#### 2. LinearLinearSubgraph

It is applicable to the structure of two consecutive linear layers:

```python
y = linear2(linear1(x))
```

**Solution:**
- Calculate the scaling factor based on the weight of linear2.
- Calculate the activation scaling factor based on the average activation value output by linear1.
- Apply forward scaling to linear2.
- Apply reverse scaling (1/scales) to linear1.

#### 3. OVSubgraph (attention output-value subgraph)

It is applicable to the output projection and value projection in the attention mechanism:
- MHA (multi-head attention) is supported.
- MQA (multi-query attention) is supported.
- GQA (grouped query attention) is supported.

**Solution:**
- Calculate the scaling factor based on the weight of o_proj.
- Calculate the activation scaling factor based on the average activation value output by v_proj.
- Apply forward scaling to o_proj.
- Apply reverse scaling (1/scales) to v_proj.

#### 4. UpDownSubgraph (Up Projection - Down Projection Shadow Image)

It is applicable to the MLP gating mechanism:

```python
y = down_proj(ReLU(gate_proj(x)) * up_proj(x))
```

**Solution:**
- Calculate the scaling factor based on the weight of down_proj.
- Calculate the activation scaling factor based on the average activation value output by up_proj.
- Apply forward scaling to down_proj.
- Apply reverse scaling (1/scales) to up_proj.

### Implementation

The algorithm is implemented in `msmodelslim/processor/anti_outlier/flex_smooth/processor.py`. The processing procedure is divided into two phases:

#### 1) Preprocessing phase (preprocess)

**Subgraph discovery and construction:**
- The global subgraph information is obtained through `SubgraphProcessor` to identify four types of subgraphs: `norm-linear`, `linear-linear`, `ov` and `up-down`.
- Subgraphs are filtered based on the configured `include/exclude` mode.

**Statistics collection:**
- A forward hook is installed for the linear module in all subgraphs.
- The hook collects activation statistics in the `[batch, seq, hidden_dim]` dimension.
  - **Activation tensor data**: collects the complete activation tensor for subsequent smoothing computation.
  - **Using the activation statistics of the first linear layer**: Flex AWQ SSZ uses the activation statistics of the first linear layer in the subgraph targets.

#### (2) Postprocessing phase

**Subgraph processing by priority:**
- The default priority order is as follows: `up-down` (highest) → `ov` (high) → `norm-linear` (medium) → `linear-linear` (low).
- The corresponding smoothing method is called for each subgraph type.

**Subgraph smoothing:**
- **Norm-Linear subgraph**: Smoothing is applied to the normalization layer and subsequent linear layers. Only the first two linear layers are used for alpha search (if there are more than three linear layers).
- **Linear-Linear subgraph**: Smoothing is applied to two linear layers, and the weights and biases are adjusted.
- **OV subgraph**: The connection between the output projection and value projection in the attention mechanism is processed. The QKV fusion mode is supported.
- **Up-Down subgraph**: The MLP gating mechanism is processed, and smoothing is applied to the upper and lower projection layers.

**Core of the Flex AWQ SSZ algorithm:**
- The activation scaling factor is calculated using the mean value of the activation values: `act_scales = mean(abs(act))`.
- The actual quantizer (LinearQuantizer) is used to evaluate the quantization error under different alpha parameters.
- The alpha parameter is automatically searched or configured, and the beta parameter is fixed at 0.

**Resource cleanup:**
- Clears all installed statistical hooks.
- Frees the memory for storing statistics.
- Restores the original model status.


## Application Requirements

- **Model architecture requirements**: The model must support the `FlexSmoothQuantInterface` API and correctly configure the subgraph mapping.
- **Module naming requirements**: The module name must be the same as the full path returned by `named_modules()`.
- **Supported subgraph types**: Currently, four standard subgraph types are supported: `norm-linear`, `linear-linear`, `ov` and `up-down`.
- **Module attribute requirements**: The target module must exist and have a writable `weight`. Other custom modules are not supported.
- **Model structure assumptions**: The algorithm is designed based on the standard Transformer architecture. For non-standard structures, the applicability needs to be carefully evaluated.
- **Quantization configuration requirements**: The qconfig configuration must be provided, including the activation and weight quantization modes. Generally, the SSZ method is used for weights.

## Function Description
### Usage Description

As a processor

```yaml
- type: "flex_awq_ssz" # This parameter is fixed to flex_awq_ssz, which is used to specify the processor.
  alpha: 0.8 # Activation scaling coefficient. The value ranges from 0 to 1. The default value is None (automatic search), and you can also set it to a specific value.
  qconfig: # Quantization configuration, which is mandatory.
    act: # Activation value quantization configuration.
      scope: "per_token" # Quantization scope: per_token or per_tensor.
      dtype: "int8" # Quantization data type: int8.
      symmetric: True # Whether to perform symmetric quantization. The value can be True or False.
      method: "minmax" # Quantization method: minmax or other methods.
    weight: # Weight requantization configuration.
      scope: "per_channel" # Quantization scope: per_channel.
      dtype: "int4" # Quantization data type, which can be int4 or int8.
      symmetric: True # Whether to perform symmetric quantization. The value can be True.
      method: "ssz" # Quantization method, which can be ssz (Smooth Scale Zero).
      ext: # (Optional) Extension configuration.
        step: 10 # Step parameter of the SSZ method.
  enable_subgraph_type: # A string list, specifying the types of subgraphs to be enabled. By default, all four types are enabled.
    - 'norm-linear'
    - 'linear-linear'
    - 'ov'
    - 'up-down'
  include: # Included layers. Wildcard characters are supported.
    - "*"
  exclude: # Excluded layers. Wildcard characters are supported.
    - "*self_attn*"
```

### YAML configuration example

```yaml
spec:
  process:
    - type: "flex_awq_ssz"
      alpha: 0.8 # Activation scaling coefficient. The value ranges from 0 to 1. The default value is None (automatic search), and you can also set it as required.
      qconfig: # Quantization configuration. This parameter is mandatory.
        act:
          scope: "per_token"
          dtype: "int8"
          symmetric: True
          method: "minmax"
        weight:
          scope: "per_channel"
          dtype: "int4"
          symmetric: True
          method: "ssz"
          ext:
            step: 10
      enable_subgraph_type: # Types of subgraphs to be enabled.
        - 'norm-linear'
        - 'linear-linear'
        - 'ov'
        - 'up-down'
      include : ["*"] # Included layers. Wildcard characters are supported.
      exclude: ["*self_attn*"] # Excluded layers. Wildcard characters are supported.
```

### YAML configuration fields

| Field| Description| Description|
|--------|------|------|
| type | Processor type ID.| The value is fixed to "flex_awq_ssz", which identifies that this is a flexible activation-aware requantization smooth processor.|
| alpha | Activation scaling weight coefficient| A floating point number between 0 and 1, which controls the degree of influence of activation on the scaling factor. The default value is None (automatic search).|
| qconfig | Quantization configuration| Quantization configuration of the activation value (act) and weight (weight), which is mandatory and used for actual quantizer evaluation.|
| qconfig.act | Activation value quantization configuration| Contains fields such as scope, dtype, symmetric, and method, specifying the quantization mode of the activation value.|
| qconfig.weight | Weight requantization configuration| Contains fields such as scope, dtype, symmetric, method, and ext, specifying the quantization mode of the weight. Generally, the SSZ method is used.|
| enable_subgraph_type | Enabled subgraph types| List of supported subgraph types, including "norm-linear", "linear-linear", "ov", and "up-down".|
| include | Included layers| Wildcard matching is supported.|
| exclude | Excluded layers| Wildcard matching is supported.|

## Model adaptation

### APIs and Data Structures

Flex AWQ SSZ uses the same APIs as Flex Smooth Quant.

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
    fusion_type: str = "none" # Fusion type, for example, none, qkv, or custom.
    num_attention_heads: Optional[int] = None # Number of attention heads.
    num_key_value_heads: Optional[int] = None # Number of key-value heads
    custom_config: Optional[Dict[str, Any]] = None # Custom configuration

@dataclass
class AdapterConfig:
    """Subgraph adapter configuration"""
    subgraph_type: str # Subgraph type: norm-linear, linear-linear, ov, or up-down
    mapping: Optional[MappingConfig] = None # Module mapping
    fusion: FusionConfig = field(default_factory=lambda: FusionConfig()) # Fusion configuration

# Model adaptation to the Flex AWQ SSZ algorithm API (same as Flex Smooth Quant)
class FlexSmoothQuantInterface(ABC):
    @abstractmethod
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """
        Returns the configuration of all subgraphs in the model that can be processed using the Flex AWQ SSZ algorithm.

        Returns:
            List[AdapterConfig]: Subgraph configuration list. Each configuration contains the following information:
                - subgraph_type: Subgraph type
                - mapping: Mapping from the source module to the target module
                - fusion: Fusion configuration (such as QKV fusion)
        """
        pass
```

### Adaptation Procedure

**Prerequisites:**
- The model needs to inherit the `FlexSmoothQuantInterface` API (same as Flex Smooth Quant).
- The module name must be the same as the full path returned by `named_modules()`.
- Supported subgraph types: `norm-linear`, `linear-linear`, `ov` and `up-down`.
- The `subgraph_type` and `mapping` parameters in the configuration are mandatory.
- When `FusionConfig` is configured and `fusion_type` is set to qkv, num_attention_heads and num_key_value_heads must be specified.

**Procedure:**
1. **Inherited interface**: The model adapter inherits the `FlexSmoothQuantInterface` interface and implements the `get_adapter_config_for_subgraph()` method.
2. **Subgraph mapping configuration**: Configure four types of subgraph mapping relationships for each layer.
   - **Norm-Linear subgraph**: mapping from the normalization layer to the subsequent linear layer
   - **OV subgraph**: mapping from the V projection to the O projection in the attention mechanism
   - **Up-Down subgraph**: mapping from the upper projection to the lower projection in the MLP gating mechanism
   - **Linear-Linear subgraph**: mapping between consecutive linear layers
3. **Module path**: Use the complete module path, for example, `model.layers.{i}.self_attn.q_proj`.

**Reference implementation**: For details, see the `Qwen3ModelAdapter` implementation in `msmodelslim/model/qwen3/model_adapter.py`.

### Configuration Example

The following is a typical configuration example of the Transformer layer (the same as that of Flex Smooth Quant):

```python
def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
    adapter_config = []
    for layer_idx in range(self.config.num_hidden_layers):
        # 1. Norm-Linear mapping from the input layer to the QKV projection.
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

        # 2. Norm-Linear mapping of the post-attention layer to the MLP projection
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
**Symptom**: When `include/exclude` is not hit, the log indicates that the pattern is not matched. 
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

### 5. Missing qconfig configuration
**Symptom**: An error message is displayed, indicating that qconfig is a mandatory parameter. 
**Solution**: Add the qconfig field to the YAML configuration, which contains the quantization configurations of the activation and weight.

### 6. Incorrect mapping
**Symptom**: The `source` and `targets` in `MappingConfig` point to incorrect modules. 
**Solution**: Check whether the `source` and `targets` in the `MappingConfig` file are pointing to the correct module.
