# AWQ: Activation-aware Weight Quantization Algorithm

## Overview

- **Overview**: Activation-aware weight quantization (AWQ) is an algorithm used to suppress activation outliers during the quantization of large language models. This algorithm automatically searches for the optimal scaling factor by observing the statistical characteristics of activation values, and scales the activation values before requantization. This effectively reduces quantization errors while maintaining model accuracy. The core idea of AWQ is that not all weights are equally important to the model output. By identifying and protecting important weight channels based on the activation value distribution, better accuracy can be achieved in low-bit quantization scenarios.
- **Core idea**: The core idea of the AWQ algorithm is to use the mean value of activation values to measure the importance of each weight channel, and to find the scaling factor that minimizes the quantization error through grid search. The algorithm scales and quantizes the linear layer weights in each subgraph, and selects the optimal scaling ratio by comparing the mean squared error (MSE) between the quantization result and the floating-point benchmark result.

## Preparations

Install the msModelSlim tool. For details, see [msModelSlim Tool Installation Guide](../../getting_started/install_guide.md).

## Principles and Implementation

### Principle

The AWQ algorithm uses the following formula to calculate the scaling factor:

```text
scales = act_mean.pow(ratio).clamp(min=1e-4)
scales = scales / sqrt(scales.max() * scales.min())
```

Note that:

- `act_mean` is the per-channel mean value of the absolute activation values (`mean(abs(act))`), which reflects the importance of each channel.
- `ratio` is the scaling factor, which is searched in the `[0, 1)` range with a step of `1/n_grid`.
- `n_grid` is the number of steps for grid search. The default value is 20, which controls the search precision.

**Key features:**

1. **Importance evaluation based on the activation mean value**: The per-channel mean value of the absolute activation values is used to reflect the importance of weight channels. Channels with larger mean values are more protected during quantization.
2. **Grid search for optimal scaling**: Different `ratio` values are traversed within the `[0, 1)` range with a step size of `1/n_grid`, and the quantization error under each candidate scaling factor is evaluated.
3. **Realistic quantizer evaluation**: The quantized weights are quantized using the real requantization (`AutoWeightQuantizer`) operator, and the MSE error between the quantization result and the floating-point benchmark is calculated.
4. **Block-level error evaluation**: The quantization error is evaluated at the block level by automatically discovering the lowest common ancestor (LCA) of the target module and caching its input parameters, instead of focusing only on the weight error of a single linear layer.

**Scaling factor search process**

1. **Initialization**: Collect the activation value mean and the input parameter cache of the ancestor module (automatically discovered by the LCA).
2. **Benchmark inference**: Perform inference on the ancestor module using the original floating-point weights to obtain the floating-point benchmark outputs (golden outputs).
3. **Grid search**: Traverse the `ratio` values within the `[0, 1)` range with a step size of `1/n_grid`.
   - Calculate the scaling factor: `scales = act_mean.pow(ratio).clamp(min=1e-4)`
   - Normalize the scaling factor: `scales = scales / sqrt(max(scales) * min(scales))`
   - Apply the scaling to the weights of the target linear layer: `weight *= scales`
   - Quantize the scaled weights using the quantizer.
   - Reversely scale the quantized weights: `weight = quantized_weight / scales`
   - Perform inference on the intermediate module and calculate the MSE error.
   - Restore the original weights.
4. **Select the optimal parameters**: Select the scaling factor corresponding to the `ratio` that minimizes the MSE error.
5. **Application scaling**: The optimal scaling factor is fused into the weights of the subgraph through `SubgraphFusionFactory`.

### Supported Subgraph Types

The AWQ algorithm supports five types of subgraphs:

#### 1. NonFusionSubgraph

This subgraph is applicable to scenarios where fusion is not required. That is, `source` in `MappingConfig` is set to `None`, and only the `targets` linear layer list is specified. When the model structure does not comply with the standard norm-linear, linear-linear, ov, or up-down pattern, the non-fusion subgraph can be used to directly perform AWQ scaling on the target linear layer.

**Solution:**

- Search for scaling factors using all `targets` linear layers.
- Perform block-level error evaluation using the automatically discovered lowest common ancestor (LCA) module.
- After the optimal scaling factor is found, only forward scaling is applied to the target linear layer (backward scaling of the source module is not involved).

**Triggering condition:** In `AdapterConfig`, if `MappingConfig.source` is set to `None`, the framework automatically processes it as a non-fusion subgraph.

#### 2. NormLinearSubgraph

This subgraph is applicable to structures that contain normalization layers and multiple linear layers, for example:

```python
x = norm(x)
y = torch.cat([linear(x) for linear in linears], dim=-1)
```

**Solution:**

- Search for scaling factors using all target linear layers.
- Perform block-level error evaluation using the automatically discovered lowest common ancestor (LCA) module.
- After the optimal scaling factor is found, apply backward scaling (`1/scales`) to the normalization layer and forward scaling to the linear layer.

#### 3. LinearLinearSubgraph

This subgraph is applicable to the structure with two consecutive linear layers.

```python
y = linear2(linear1(x))
```

**Solution:**

- Searches for scaling factors based on the `linear2` weights.
- Evaluates block-level errors using the automatically discovered LCA module.
- Applies forward scaling to `linear2` and backward scaling to `linear1` (`1/scales`).

#### 4. OVSubgraph (attention output-value subgraph)

Applicable to the output projection and value projection in the attention mechanism:

- Supports multi-head attention (MHA).
- Supports multi-query attention (MQA).
- Supports group query attention (GQA).

**Solution:**

- Searches for scaling factors based on the `o_proj` weights.
- Evaluates block-level errors using the automatically discovered LCA module.
- Applies forward scaling to `o_proj` and backward scaling to `v_proj` (`1/scales`).

#### 5. UpDownSubgraph (up-down projection subgraph)

Applicable to the MLP gating mechanism:

```python
y = down_proj(ReLU(gate_proj(x)) * up_proj(x))
```

**Solution:**

- Searches for scaling factors based on the `down_proj` weights.
- Evaluates block-level errors using the automatically discovered LCA module.
- Applies forward scaling to `down_proj` and backward scaling to `up_proj` (`1/scales`).

### Code architecture

The code of the AWQ algorithm is organized in the `msmodelslim/processor/anti_outlier/awq/` directory.

| File                                                                                                 | Core Class/Function                                       | Responsibility                                                |
| ----------------------------------------------------------------------------------------------------- | -------------------------------------------------- | ---------------------------------------------------- |
| [`processor.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/processor/anti_outlier/awq/processor.py)                     | `AWQProcessor`, `AWQProcessorConfig`               | Processor entry, which manages the preprocessing and postprocessing processes and automatically discovers LCA.   |
| [`api.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/processor/anti_outlier/awq/api.py)                                 | `awq()`, `awq_impl_*()`                            | AWQ distribution and implementation of each subgraph type                           |
| [`best_scales_search.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/processor/anti_outlier/awq/best_scales_search.py)   | `AWQSearcher`, `AWQBestScalesSearcher`             | Scaling factor grid search logic                                |
| [`awq_stats_collector.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/processor/anti_outlier/awq/awq_stats_collector.py) | `AWQStatsCollector`                                | Activates statistics collection (mean value and kwargs cache) and uses the global context.|
| [`common.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/processor/anti_outlier/awq/common.py)                           | `AWQConfig`, `AWQContext`, `offload()`, `onload()` | Algorithm configuration, runtime context, and tensor device migration tool            |
| [`interface.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/processor/anti_outlier/awq/interface.py)                     | `AWQInterface`                                     | Abstract APIs to be implemented by the model adapter                        |

**Key classes:**

- **`AWQConfig`**: algorithm configuration, including version (distribution version number) and awq_searcher (AWQSearcher instance).
- **`AWQContext`**: runtime context, including act_mean (channel-wise activation mean tensor), inspect_module (ancestor module for block-level evaluation), and inspect_module_args (cached input parameter list, which is offloaded to the CPU using offload()).
- **`AWQStatsCollector`**: Installs forward hooks (to collect activation mean values) and forward pre-hooks (to cache kwargs) for the target module through HookManager. The statistics are stored in the AWQ namespace of the global IContext, and incremental mean value updates are supported.
- **`offload()` / `onload()`**: Recursively migrates all tensors in the value tree to the specified device to save the GPU memory for CPU offloading. By default, `offload()` is moved to the CPU, and `onload()` moves the tensor back to the compute device during inference.

### Implementation

The processing procedure is divided into two phases:

#### 1) Preprocessing phase (preprocess)

**Subgraph discovery and construction:**

- The global subgraph information is obtained using the `get_adapter_config_for_subgraph()` method of `AWQInterface` to identify the subgraph type: `norm-linear`, `linear-linear`, `ov` or `up-down`. When `MappingConfig.source` is `None`, the subgraph is automatically identified as a non-fused subgraph (`NonFusionSubgraph`).
- Filters subgraphs based on the configured `include/exclude` mode.

**Statistics collection:**

- Installs a forward hook for the target linear module in the subgraph to collect statistics on the mean activation value.
- The lowest common ancestor (LCA) of the target module is automatically discovered by `_find_lowest_common_ancestor()`, and a forward pre-hook is installed for it to cache input parameters (kwargs) for subsequent block-level error evaluation. You do not need to manually specify `module2inspect` in `MappingConfig`.
- The statistics are stored in the AWQ namespace (`IValidatedState`) of the global `IContext` instead of the local dictionary of the processor.
- The hook collects activation statistics in the `[batch, seq, hidden_dim]` dimension:
  - **Activation mean**: collects the mean activation value of the absolute value of the activation value channel by channel. The incremental mean algorithm is used to support data of multiple batches.
  - **Intermediate parameter caching**: uses a common `list` and the `offload()` function to cache the input parameters of the intermediate module, and automatically offloads the tensor to the CPU to save the GPU memory.

#### (2) Postprocessing phase

**Subgraph processing by priority:**

- The subgraphs are processed in the default priority order: `up-down` (highest) → `ov` (high) → `norm-linear` (medium) → `linear-linear` (low).
- Each subgraph type calls the corresponding AWQ processing method.

**Subgraph AWQ processing:**

- **Build the AWQ context**: Obtain the activation average of the target module from the global context, automatically discover the ancestor module through LCA and obtain the input parameter cache of the ancestor module, and parse the ancestor module instance through `_resolve_module()` to build the `AWQContext`. During inference, the parameters are moved back to the compute device through `onload()`.
- **Perform AWQ search**: Call the `AWQBestScalesSearcher.search()` method to search for the optimal scaling factor on the ancestor module.
- **Apply the scaling factor**: Use `SubgraphFusionFactory` to integrate the optimal scaling factor into the subgraph and adjust the weights of the source and target modules.

**Resource cleanup**:

- Stop the observation of all hooks.
- Clear the statistics memory.

## Application Requirements

- **Model architecture**: The model must support the `AWQInterface` API and correctly configure the subgraph mapping.
- **Module naming**: The module name must be the same as the full path returned by `named_modules()`.
- **Supported subgraph types**: Currently, four standard fusion subgraph types (`norm-linear`, `linear-linear`, `ov` and `up-down`) and non-fusion subgraphs (automatically triggered when `source` is set to `None`) are supported.
- **Module attributes**: The target module must exist and have a writable `weight`. Other custom modules are not supported.
- **Model structure**: The algorithm is designed based on the standard Transformer architecture. For non-standard structures, the applicability needs to be carefully evaluated.
- **Runtime context requirements**: AWQ depends on `ContextManager` to provide global `IContext`. Runner(`GeneratedRunner` / `LayerWiseRunner`) automatically creates and manages the context during execution.

## Description

### Usage Description

**Import path**:

```python
from msmodelslim.processor.anti_outlier.awq import AWQProcessor, AWQProcessorConfig, AWQInterface
from msmodelslim.core.graph.adapter_types import AdapterConfig, MappingConfig, FusionConfig
```

Used as a processor

```yaml
- type: "awq" # This parameter is fixed to `awq`, which is used to specify the processor.
  weight_qconfig: # Weight requantization configuration. This parameter is mandatory.
    scope: "per_channel" # Quantization scope: per_channel.
    dtype: "int4" # Quantization data type: int4 or int8.
    symmetric: True # Whether to perform symmetric quantization. The value can be True or False.
    method: "minmax" # Quantization method: minmax.
  n_grid: 20 # Number of steps for grid search. The default value is 20. A larger value indicates a more refined search but takes more time.
  enable_subgraph_type: # List of strings, specifying the types of subgraphs to be enabled. By default, all four types are enabled.
    - "norm-linear"
    - "linear-linear"
    - "ov"
    - "up-down"
  include: # Included layers. Wildcard characters are supported.
    - "*"
  exclude: # Excluded layers. Wildcard characters are supported.
    - ""
```

### YAML configuration example

```yaml
spec:
  process:
    - type: "awq"
      weight_qconfig: # Weight requantization configuration. This parameter is mandatory.
        scope: "per_channel"
        dtype: "int4"
        symmetric: True
        method: "minmax"
      n_grid: 20 # Number of steps for grid search. The default value is 20.
      enable_subgraph_type: # Enabled subgraph types.
        - "norm-linear"
        - "linear-linear"
        - "ov"
        - "up-down"
      include : ["*"] # indicates the layers to be included. Wildcards are supported.
      exclude: [] # Excluded layers. Wildcards are supported.
```

### YAML configuration fields

| Field              | Description          | Description                                                                               |
| -------------------- | -------------- | ----------------------------------------------------------------------------------- |
| type                 | Processor type ID| Fixed value "awq", which is used to identify the activation-aware quantization processor.                              |
| weight_qconfig       | Quantization configuration  | Mandatory. It contains fields such as scope, dtype, symmetric, and method, which are used for actual quantization evaluation during the search.|
| n_grid               | Number of steps for grid search  | The value is a positive integer. The default value is 20. This parameter controls the search precision. A larger value indicates a more refined search, but the search takes a longer time.                     |
| enable_subgraph_type | Enabled subgraph types| List of supported subgraph types, including "norm-linear", "linear-linear", "ov", and "up-down".          |
| include              | Included layers      | Wildcard matching is supported.                                                                   |
| exclude              | Excluded layers      | Wildcard matching is supported.                                                                   |

## Model adaptation

### APIs and Data Structures

The AWQ uses the following APIs and data structures:

```python
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod

@dataclass
class MappingConfig:
    """Module mapping configuration"""
    targets: List[str] # List of target module names, for example, ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"].
    source: Optional[str] = None # Source module name, for example, "model.layers.0.input_layernorm". If this parameter is set to None, the subgraph is not fused.

@dataclass
class FusionConfig:
    """Fusion configuration, supporting advanced functions such as QKV fusion."""
    fusion_type: str = "none" # Fusion type, such as none, qkv, and custom.
    num_attention_heads: Optional[int] = None # Number of attention heads
    num_key_value_heads: Optional[int] = None # Number of key-value heads
    custom_config: Optional[Dict[str, Any]] = None # Custom configuration

@dataclass
class AdapterConfig:
    """Subgraph adapter configuration"""
    subgraph_type: str # Subgraph type: norm-linear, linear-linear, ov, or up-down
    mapping: Optional[MappingConfig] = None # Module mapping
    fusion: FusionConfig = field(default_factory=lambda: FusionConfig()) # Fusion configuration

# Model adaptation to the AWQ algorithm
class AWQInterface(ABC):
    @abstractmethod
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """
        Returns the configurations of all subgraphs that can be processed by the AWQ algorithm in the model.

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

- The model needs to inherit the `AWQInterface` API.
- The module name must be the same as the complete path returned by `named_modules()`.
- Supported subgraph types: `norm-linear`, `linear-linear`, `ov` and `up-down`.
- The `subgraph_type` and `mapping` parameters in the configuration are mandatory.
- The parent module for block-level error evaluation is automatically discovered by the lowest common ancestor (LCA) algorithm and does not need to be manually configured.
- When `FusionConfig` is configured and `fusion_type` is set to `qkv`, `num_attention_heads` and `num_key_value_heads` must be specified.

**Procedure:**

1. **Inherited interface**: The model adapter inherits the `AWQInterface` interface and implements the `get_adapter_config_for_subgraph()` method.
2. **Configuring subgraph mapping**: Configure the subgraph mapping for each layer. The framework automatically discovers the parent module used for evaluation through the LCA algorithm.
   - **Non-fused subgraph**: Set `source` to `None` and specify only the `targets` linear layer list. The framework automatically processes the subgraph as a non-fused subgraph.
   - **Norm-Linear subgraph**: mapping from the normalization layer to the subsequent linear layer.
   - **OV subgraph**: mapping from the V projection to the O projection.
   - **Up-Down subgraph**: mapping from the up projection to the down projection.
   - **Linear-Linear subgraph**: mapping from consecutive linear layers.
3. **Specifying the module path**: Use the complete module path, for example, `model.layers.{i}.self_attn.q_proj`.

**Reference implementation**: For details, see the [`Qwen2ModelAdapter`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/model/qwen2/model_adapter.py#L42) implementation in [`msmodelslim/model/qwen2/model_adapter.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/model/qwen2/model_adapter.py).

### Configuration Example

The following is a typical configuration example of the Transformer layer:

```python
def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
    adapter_configs: List[AdapterConfig] = []
    for i in range(self.config.num_hidden_layers):
        layer_prefix = f"model.layers.{i}"

        # 1. Norm-Linear mapping from the input layer to the QKV projection
        norm_linear_attn = MappingConfig(
            source=f"{layer_prefix}.input_layernorm",
            targets=[
                f"{layer_prefix}.self_attn.k_proj",
                f"{layer_prefix}.self_attn.q_proj",
                f"{layer_prefix}.self_attn.v_proj",
            ],
        )

        # 2. Norm-Linear mapping from the post-attention layer to the MLP projection
        norm_linear_mlp = MappingConfig(
            source=f"{layer_prefix}.post_attention_layernorm",
            targets=[
                f"{layer_prefix}.mlp.gate_proj",
                f"{layer_prefix}.mlp.up_proj",
            ],
        )

        # 3. Up-Down mapping of the MLP gating mechanism.
        up_down_mapping = MappingConfig(
            source=f"{layer_prefix}.mlp.up_proj",
            targets=[f"{layer_prefix}.mlp.down_proj"],
        )

        # 4. OV mapping in the attention mechanism (source is v_proj, and targets is o_proj)
        ov_mapping = MappingConfig(
            source=f"{layer_prefix}.self_attn.v_proj",
            targets=[f"{layer_prefix}.self_attn.o_proj"],
        )

        # 5. Example of a non-fused subgraph (source is None, only targets are specified, and the LCA automatically discovers and evaluates the parent module)
        non_fusion_mapping = MappingConfig(
            source=None,
            targets=[
                f"{layer_prefix}.self_attn.q_proj",
                f"{layer_prefix}.self_attn.k_proj",
            ],
        )

        adapter_configs.extend([
            AdapterConfig(subgraph_type="norm-linear", mapping=norm_linear_attn),
            AdapterConfig(subgraph_type="norm-linear", mapping=norm_linear_mlp),
            AdapterConfig(subgraph_type="ov", mapping=ov_mapping),
            AdapterConfig(subgraph_type="up-down", mapping=up_down_mapping),
            # Non-fused subgraph: subgraph_type must be a valid type. If source is None, non-fusion processing is triggered.
            AdapterConfig(subgraph_type="norm-linear", mapping=non_fusion_mapping),
        ])

    return adapter_configs
```

### Differences from Flex AWQ SSZ

| Feature            | AWQ                                       | Flex AWQ SSZ                            |
| ---------------- | ----------------------------------------- | --------------------------------------- |
| Scaling factor calculation    | `act_mean.pow(ratio)` grid search           | `A_scale**alpha / W_scale**beta`        |
| Error evaluation method    | Block-level evaluation (inference of ancestor modules automatically discovered by LCA)| Using `LinearQuantizer` for evaluation            |
| Parameter search space    | `ratio` ∈ `[0, 1)`, step `1/n_grid`      | `alpha` ∈ `[0, 1]`, step 0.05, `beta=0`|
| Configuration interface        | `AWQInterface`                            | `FlexSmoothQuantInterface`              |
| `module2inspect` | Automatic discovery (LCA algorithm), no manual configuration required        | Not required                                 |
| `qconfig`        | Only requantization configuration is required.                         | Activation and requantization configuration are required.                  |

## FAQ

### 1. The module name does not match.

**Symptom**: When `include/exclude` is not hit, the log indicates that the pattern is not matched. 
**Solution**: Check whether the complete module name is the same as the path returned by `named_modules()`.

### 2. Subgraph configuration error

**Symptom**: The configuration returned by `get_adapter_config_for_subgraph()` is incorrect. 
**Solution**: Check whether the `source` and `targets` fields in the configuration are correct.

### 3. The module does not exist.

**Symptom**: The module name specified in the configuration does not exist in the model. 
**Solution**: Use the `model.named_modules()` to verify whether the module exists.

### 4. Unsupported subgraph type

**Symptom**: The configured subgraph type is not supported. 
**Solution**: Ensure that the configured subgraph type is in the `enable_subgraph_type` list.

### 5. Ancestor module not found

**Symptom**: The log message "No name found for inspect module of subgraph" is displayed, and the subgraph is skipped. 
**Solution**: Check whether the module names in the `targets` have a reasonable common path prefix and ensure that the lowest common ancestor module exists in the model.

### 6. Missing activation statistics

**Symptom**: The log message "No activation mean for target module" is displayed, and the subgraph is skipped. 
**Solution**: Ensure that the calibration data is sufficient and the forward inference of the model is properly executed so that the hook can correctly collect activation statistics.

### 7. Empty intermediate parameter cache

**Symptom**: The log message "No kwargs cache for parent module" is displayed, and the subgraph is skipped. 
**Solution**: Ensure that the ancestor module automatically discovered by the LCA is correctly triggered during forward inference, and check whether the module path in the `targets` is correct.
