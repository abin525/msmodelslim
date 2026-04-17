# Flex Smooth Quant: Description of the Flexible Smooth Quantization Algorithm

## Overview

- **Overview**: Flex Smooth Quant is an algorithm used to suppress activation outliers during the quantization of large language models. This algorithm dynamically adjusts the scaling factors of weights and activations to effectively reduce quantization errors while maintaining model accuracy. Unlike traditional smoothing algorithms, Flex Smooth Quant offers more flexible parameter configurations, enabling adaptive adjustments based on different model architectures and quantization requirements.
- **Core idea**: The core idea of the Flex Smooth Quant algorithm is to automatically search for the optimal alpha and beta parameters through two-stage grid search, achieving a finer balance between activations and weights. This helps to strike a balance between accuracy and quantization efficiency in different quantization scenarios.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../../getting_started/install_guide.md).

## Principles and Implementation

### Principle

The Flex Smooth Quant algorithm uses the following formula to calculate the smooth scaling factor:

```
scales = (A_scale**alpha / W_scale**beta).clamp(min=1e-5)
```

Where:
- `A_scale`: scaling factor of the activation value.
- `W_scale`: scaling factor of the weight (the maximum value in each column is used).
- `alpha`: coefficient for activation scaling, which controls the degree of influence of activation on the scaling factor (between 0 and 1).
- `beta`: coefficient for weight scaling, which controls the degree of influence of weight on the scaling factor (between 0 and 1).

### Supported Subgraph Types

The Flex Smooth Quant algorithm supports the same four standard subgraph types as Iterative Smooth, and additionally supports **non-fused subgraphs** (NonFusionSubgraph):

#### 1. NormLinearSubgraph

It is applicable to the structure that contains a normalization layer and multiple linear layers, such as:

```python
x = norm(x)
y = torch.cat([linear(x) for linear in linears], dim=-1)
```

**Solution:**
- Calculate the maximum column value of all linear layer weights as the weight scaling factor.
- Apply forward scaling to each linear layer.
- Applies reverse scaling (1/scales) to the normalization layer.

#### 2. LinearLinearSubgraph

It is applicable to the structure of two consecutive linear layers:

```python
y = linear2(linear1(x))
```

**Solution:**
- Calculates the scaling factor based on the weights of linear2.
- Applies forward scaling to linear2.
- Applies reverse scaling (1/scales) to linear1.

#### 3. OVSubgraph (attention output-value subgraph)

It is applicable to the output projection and value projection in the attention mechanism:
- MHA (multi-head attention) is supported.
- MQA (multi-query attention) is supported.
- GQA (grouped query attention) is supported.

**Solution:**
- Calculates the scaling factor based on the weights of o_proj.
- Applies forward scaling to o_proj.
- Applies reverse scaling (1/scales) to v_proj.

#### 4. UpDownSubgraph (Up Projection - Down Projection Shadow Image)

It is applicable to the MLP gating mechanism:

```python
y = down_proj(ReLU(gate_proj(x)) * up_proj(x))
```

**Solution:**
- Calculates the scaling factor based on the weights of down_proj.
- Applies forward scaling to down_proj.
- Applies reverse scaling (1/scales) to up_proj.

#### 5. NonFusionSubgraph

It is applicable to the scenario where **only several linear layers are smoothed and are not fused into the previous layers**. When `source` in the mapping is `None` and only `targets` are provided, the processor performs the non-fusion operation, and the linear layers in `targets` form a non-fusion subgraph for Flex Smooth.

**Typical scenarios**
- There is no fusion-enable previous normalization/linear layer, and only outlier suppression needs to be performed on several independent linear layers.
- The structure is special and cannot be classified into norm-linear, linear-linear, ov, or up-down, but smoothing is still required for these linear layers.

**Solution:**
- Multiple linear layers in `targets` are considered as a group. The optimal scaling is obtained by performing **alpha/beta search** based on the collected activations and weights (or using the configured alpha/beta), and the unified per-channel scale is calculated.
- Apply forward scaling to the weight of each linear layer (using the NonFusionSubgraphFusion of `SubgraphFusionFactory`).
- Register a forward pre-hook (`NonFusionSmoothQuantHookIR`) on each linear layer, and apply the corresponding reverse scaling (1/scales) to the **input** during inference. This ensures that the value is consistent with the weight scaling.

**Configuration method**: In the `AdapterConfig` returned by `get_adapter_config_for_subgraph()`, set `mapping` to `MappingConfig(source=None, targets=[...])`, where `targets` is the list of full paths of the linear layers to be smoothed. `subgraph_type` can be set to `"norm-linear"` or other supported types. It only affects the internal naming and does not change the non-fusion behavior.

### Implementation

The algorithm is implemented in `msmodelslim/processor/anti_outlier/flex_smooth/processor.py`. The processing flow is divided into two phases:

#### (1) Preprocessing phase (preprocess)

**Subgraph discovery and construction:**
- Obtain global subgraph information through `SubgraphProcessor` and identify four types of subgraphs: `norm-linear`, `linear-linear`, `ov` and `up-down`.
- Filters subgraphs based on the configured `include/exclude` mode.

**Statistics collection:**
- Installs a forward hook for the linear module in all subgraphs.
- The hook collects activation statistics in the `[batch, seq, hidden_dim]` dimension.
  - **Activation tensor data**: collects the complete activation tensor for subsequent smoothing computation.
  - **Per-channel absolute maximum value**: computes the per-channel absolute maximum value of the activation value, which is used as the basis of the smoothing scaling factor.

#### (2) Postprocessing phase

**Subgraphs are processed by priority:**
- The default priority order is as follows: `up-down` (highest) → `ov` (high) → `norm-linear` (medium) → `linear-linear` (low).
- The corresponding smoothing method is called for each subgraph type.

**Subgraph smoothing:**
- **Norm-Linear subgraph**: applies smoothing to the normalization layer and subsequent linear layers.
- **Linear-Linear subgraph**: applies smoothing to two linear layers and adjusts the weights and biases.
- **OV subgraph**: processes the connection between the output projection and value projection in the attention mechanism, and supports the QKV fusion mode.
- **Up-Down subgraph**: processes the MLP gating mechanism and applies smoothing to the upper and lower projection layers.
- **Non-fused subgraph**: When `mapping.source` is `None` and `mapping.targets` is not empty, the target linear layers are grouped into a NonFusionSubgraph. After alpha/beta search (or using the configured value), the weights are scaled, and the pre-hook of the input-side scale is registered at each layer.

**Core of the Flex Smooth Quant algorithm:**
- Calculates the scaling factor for each channel based on the collected activation statistics.
- The `flex_smooth_quant` algorithm is used to perform flexible smooth quantization optimization on subgraphs.
- The smooth parameters `alpha` (activation scaling factor) and `beta` (weight scaling factor) are configurable. If they are not configured, the two-stage grid search method is used to search for the optimal alpha and beta parameters.

**Resource cleanup:**
- Clears all installed statistics hooks.
- Frees the memory for storing statistics.
- Restores the original model status.

## Application Requirements

- **Model architecture requirements**: The model must support the `FlexSmoothQuantInterface` API and correctly configure the subgraph mapping.
- **Module naming requirements**: The module name must be the same as the complete path returned by `named_modules()`.
- **Supported subgraph types**: Currently, four standard subgraph types are supported: `norm-linear`, `linear-linear`, `ov` and `up-down`. In addition, **non-fused subgraphs** are supported (that is, the linear layer list with `source=None` and only `targets` are provided in the mapping).
- **Module attribute requirements**: The target module must exist and have a writable `weight`. Other custom modules are not supported.
- **Model structure assumptions**: This algorithm is designed based on the standard Transformer architecture. For non-standard structures, you need to carefully evaluate the applicability.

## Function Description
### Usage Description

As a processor

```yaml
- type: "flex_smooth_quant" # The value is fixed to flex_smooth_quant, which is used to specify the processor.
  alpha: 0.8 # Float number, ranging from 0 to 1. The default value is None. The optimal alpha is automatically searched for by the algorithm. You can also configure the alpha, that is, the activation scaling coefficient.
  beta: 0.7 # Float number, ranging from 0 to 1. The default value is None. The optimal beta is automatically searched for by the algorithm. You can also configure the beta, that is, the weight scaling coefficient.
  enable_subgraph_type: # List of strings, specifying the types of subgraphs to be enabled. By default, all four types are enabled.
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
    - type: "flex_smooth_quant"
      alpha: 0.8 # Activation scaling coefficient, ranging from 0 to 1. The default value is None (automatic search).
      beta: 0.7 # Weight scaling coefficient, ranging from 0 to 1. The default value is None (automatic search).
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
| type | Processor type ID| Fixed value "flex_smooth_quant", which is used to identify a flexible smooth quantization processor.|
| alpha | Activation scaling coefficient| A floating point number ranging from 0 to 1, which controls the impact of activation on the scaling factor. The default value is None (automatic search).|
| beta | Weight scaling coefficient| A floating point number ranging from 0 to 1, which controls the impact of weight on the scaling factor. The default value is None (automatic search).|
| enable_subgraph_type | Enabled subgraph type| List of supported subgraph types, including "norm-linear", "linear-linear", "ov", and "up-down".|
| include | Included layers| Wildcard matching is supported.|
| exclude | Excluded layers| Wildcard matching is supported.|

## Model Adaptation {#Model Adaptation}

### APIs and Data Structures

```python
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod

@dataclass
class MappingConfig:
    """Module mapping configuration"""
    source: Optional[str] # Source module name, for example, "model.layers.0.input_layernorm". If the value is None, the subgraph is not fused and only the linear layer in targets is smoothed.
    targets: List[str] # List of target module names, for example, ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"].

@dataclass
class FusionConfig:
    """Fusion configuration, which supports advanced functions such as QKV fusion."""
    fusion_type: str = "none" # Fusion type, for example, none, qkv, or custom.
    num_attention_heads: Optional[int] = None # Number of attention heads.
    num_key_value_heads: Optional[int] = None # Number of key-value heads.
    custom_config: Optional[Dict[str, Any]] = None # Custom configuration.

@dataclass
class AdapterConfig:
    """Subgraph adapter configuration"""
    subgraph_type: str # Subgraph type. The value can be norm-linear, linear-linear, ov, or up-down. (If the subgraph is not fused, the value can also be norm-linear, which affects only the internal naming.)
    mapping: Optional[MappingConfig] = None # Module mapping.
    fusion: FusionConfig = field(default_factory=lambda: FusionConfig()) # Fusion configuration

# API for adapting the model to the Flex Smooth Quant algorithm
class FlexSmoothQuantInterface(ABC):
    @abstractmethod
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """
        Returns the configurations of all subgraphs in the model that can be processed by Flex Smooth Quant.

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
- The model needs to inherit the `FlexSmoothQuantInterface` API.
- The module name must be the same as the full path returned by `named_modules()`.
- Supported subgraph types: `norm-linear`, `linear-linear`, `ov` and `up-down`. **Non-fused subgraphs** are also supported (`mapping.source=None`, only `targets` are provided).
- The `subgraph_type` and `mapping` parameters in the configuration are mandatory.
- When `FusionConfig` is configured and `fusion_type` is set to qkv, num_attention_heads and num_key_value_heads must be specified.

**Procedure:**
1. **Inherited interface**: The model adapter inherits the `FlexSmoothQuantInterface` interface and implements the `get_adapter_config_for_subgraph()` method.
2. **Configuring subgraph mapping**: Configure the subgraph mapping for each layer.
   - **Norm-Linear subgraph**: mapping from the normalization layer to the subsequent linear layer (`source` is norm, and `targets` is the subsequent linear layer)
   - **OV subgraph**: mapping from the V projection to the O projection in the attention mechanism
   - **Up-Down subgraph**: mapping from the upper projection to the lower projection in the MLP gating mechanism
   - **Linear-Linear subgraph**: mapping between consecutive linear layers
   - **Non-fused subgraph**: `source=None`, and `targets` is the list of linear layer paths to be smoothed (which can be not fused to the previous layer).

3. **Specifying the module path**: Use the complete module path, for example, `model.layers.{i}.self_attn.q_proj`.

**Reference implementation**: For details, see the implementation of `Qwen3ModelAdapter` in `msmodelslim/model/qwen3/model_adapter.py`.

### Configuration Example

The following is a typical configuration example of the Transformer layer:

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

        # 5. Example of non-fused subgraphs: Flex Smooth is performed only on several linear layers and is not fused to the previous layer (source is set to None).
        # non_fusion_config = AdapterConfig(
        #     subgraph_type="norm-linear",
        #     mapping=MappingConfig(
        #         targets=[
        #             f"model.layers.{layer_idx}.some_module.linear_a",
        #             f"model.layers.{layer_idx}.some_module.linear_b",
        #         ]
        #     )
        # )
        # adapter_config.append(non_fusion_config)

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

### 6. Mapping error
**Symptom**: The `source` and `targets` in `MappingConfig` point to an incorrect module. 
**Solution**: Check whether the `source` and `targets` in the `MappingConfig` file are pointing to the correct module.
