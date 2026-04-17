# Standing High With Experience Tuning Algorithm

## Overview

Standing High With Experience is an automatic tuning policy based on the Standing High algorithm and **expert experience**. This policy automatically generates a complete configuration for the Standing High algorithm based on expert experience. You only need to specify the **quantization type** (`quant_type`) and **model structure configuration** (`structure_configs`), without the need to provide a complete quantization configuration.

The generated complete configuration is entrusted to the Standing High policy for execution. Therefore, the Standing High With Experience algorithm is the same as the Standing High algorithm in terms of the Standing High process (including binary search for the minimum rollback level, Standing High process, and outlier suppression policy traversal). The only difference is that the **configuration source** is automatically filled in based on expert experience.

## Algorithm Principles

The core idea of Standing High With Experience is **configuration simplification and expert experience filling**. The process consists of the following three phases:

1. **User side**: Only `quant_type` (such as `w8a8` and `w4a8`) and `structure_configs` (such as GQA, FFN, and their `include`/`exclude` modes) need to be configured.
2. **Policy side**: The complete configuration for the Standing High algorithm is generated based on `quant_type` and `structure_configs` based on expert experience, and then assembled into `StandingHighStrategyConfig`.
3. **Execution**: The generated configuration is delivered to `StandingHighStrategy` for standing high. The subsequent operations are the same as those in [Standing High](standing_high.md). The configuration is iteratively optimized until the optimal configuration that meets the accuracy requirement is obtained.

## Key Parameter

### type - Policy type

**Function**: Specifies the tuning algorithm type. When the standing high based on expert experience is used, set this parameter to `standing_high_with_experience`.

**Type**: `string`

**Value**: `standing_high_with_experience`

### quant_type - Quantization type

**Function**: Specifies the target quantization type, which must be within the `supported_quant_types` range in the expert experience file `expert_experience.yaml`. Common values are `w8a8` and `w4a8`.

**Type**: `string`

**Example**: `w8a8` and `w4a8`

**Note**: The expert experience selects the corresponding quantization configuration template and outlier suppression policy list based on this parameter.

### structure_configs - Model structure configuration list

**Function**: Describes the structure type of the current model and the quantization scope (include/exclude) of each module, which is used to search for the quantization configuration corresponding to each structure from the expert experience.

**Type**: `list`. Each element is an object containing the following fields:

| Field  | Description        | Type | Mandatory/Optional| Description|
|----------|--------------|-------|-----------|------|
| type     | Structure type    | string | Yes| For example, `GQA`, `FFN`, `MHA` and `MoE` must be included in the expert experience.|
| include  | Included patterns  | list[string] | Yes| Pattern for matching module names. The value cannot be an empty list or contain an empty string, for example, `["*self_attn*"]` or `["*mlp*"]`.|
| exclude  | Excluded patterns  | list[string] | No| Pattern of module names to be excluded, for example, `["*kv_b_proj"]`.|

**Note**: `include` and `exclude` use wildcards (such as `*`) to match the **module names in the model** (that is, the complete name of the linear layer corresponding to the weight, for example, `model.layers.0.self_attn.q_proj`). **include** indicates the modules that belong to the current structure type. Only the modules that are matched by include will use the expert experience corresponding to the type. **exclude** indicates the modules to be excluded from the modules that are matched by include. It is used to separately process some layers in the same structure. During configuration, you can fill in the value based on the naming rules of each substructure based on the model structure name, ensuring that the include/exclude value is consistent with the actual structure type of the model.

Example:

```yaml
structure_configs:
  - type: "GQA"
    include:
      - "*self_attn*"
    exclude:
      - "*kv_b_proj*"
  - type: "FFN"
    include:
      - "*mlp*"
```

## Comparison with Standing High

| Dimension          | Standing High | Standing High With Experience |
|----------------|---------------|--------------------------------|
| Configuration complexity    | Initial quantization configuration and outlier suppression policy need to be manually written.| Only the quantization type and model structure are required.|
| Execution logic  | Consistent          | Consistent (using the same set of StandingHighStrategy)|
| Application Scenarios      | Fine-grained control over each quantization item and strategy is required.| Out-of-the-box use and automatic strategy selection based on the model structure are required.|

## Example

### Configuration File Example

```yaml
strategy:
  type: standing_high_with_experience
  quant_type: w8a8
  structure_configs:
    - type: "GQA"
      include:
        - "*self_attn*"
    - type: "FFN"
      include:
        - "*mlp*"
```

## Algorithm Features

1. **Out-of-the-box use**: You do not need to manually provide the initial quantization configuration and outlier suppression strategy, which simplifies the configuration and helps you quickly get started.
2. **Expert experience-driven**: The quantization configuration and strategy are managed by the preset expert experience template, facilitating maintenance and reuse.
3. **Consistent effect with Standing High**: The binary search, peak detection, and strategy traversal logic of Standing High are reused in the execution phase to maximize the number of quantization layers while ensuring accuracy.
4. **High scalability**: When a new quantization type or structure type is added, only the expert experience configuration needs to be updated, and the strategy code does not need to be modified. This makes the strategy flexible and easy to extend.

## Precautions

1. **Supported expert experience**: Currently, expert experience supports only **LLM model** quantization. The supported quantization types are `w8a8` and `w4a8`. The supported substructure types are MHA, GQA, MLA, FFN, MoE, DSA, SWA, and GatedDeltaNet. For details, see the `expert_experience.yaml` file.
2. **Non-overlapping structure_configs**: The include/exclude ranges of each configuration must be **non-overlapping** (orthogonal), that is, each layer is covered by only one configuration. Otherwise, the same layer may be quantized repeatedly, resulting in abnormal results.
3. **Inference engine and rollback support**: Similar to Standing High, ensure that the inference engine (such as vLLM-Ascend) supports unquantization. When hybrid operators are used, any rollback may not be supported. Confirm the rollback based on the actual environment.
