# Automatic Tuning Configuration Protocol

## Overview

### Introduction to Configuration Protocols

The automatic tuning configuration protocol uses a hierarchical structure. The top layer contains two core fields.

- **strategy**: tuning strategy configuration, which defines the quantization configuration generation strategy and basic quantization configuration.
- **evaluation**: evaluation service configuration, which defines the model accuracy evaluation method and parameters related to the startup of the quantized model service.

### Configuration File Location

You need to customize the tuning configuration file. For details, see the configuration file format in the `docs/zh/feature_guide/auto_tuning/example` directory.

## Basic Configuration Protocol for Automatic Tuning

### Basic configuration structure

```yaml
strategy:
  type: <strategy_type> # tuning strategy type, for example, standing_high.
  # Configuration specific to a strategy. Different strategy types have different configuration fields.
  # For details, see the corresponding algorithm document, for example, [Standing High Tuning Algorithm](../algorithms_instruction/standing_high.md).
  template:
    # Basic quantization configuration. For details, see the one-click quantization configuration protocol.
  metadata:
    config_id: <config_id>
    label:
      w_bit: 8
      a_bit: 8
      is_sparse: false
      kv_cache: false

evaluation:
  type: service_oriented
  demand:
    expectations:
      - dataset: gsm8k
        target: 83 # Target accuracy, in percentage. 83 indicates 83%.
        tolerance: 2 # Tolerance, in percentage. 2 indicates ±2%.
  evaluation:
    type: aisbench
    precheck: # (Optional) Pre-check configuration list before formal evaluation.
      # Pre-check configuration list. Each element contains the type field.
    # Other evaluation tool configurations
  inference_engine:
    # Inference engine configuration
```

## Configuration Field Details

### strategy: tuning strategy configuration

**Function**: Defines the tuning strategy type, parameters, and basic quantization configuration.

#### type: strategy type

**Function**: Specifies the type of the tuning algorithm. Different strategy types correspond to different tuning algorithms.

**Type**: `string`

**Value range**: The value is determined by the implemented tuning policy, for example, `standing_high`. For details about the algorithm description, see the related documents in the [Algorithm Description](../../algorithms_instruction/) directory, for example, [Standing High Tuning Algorithm](../../algorithms_instruction/standing_high.md).

#### Policy-specific configuration fields

Different tuning policy types may have different specific configuration fields. For example, the `standing_high` policy contains the `anti_outlier_strategies` field, which is used to configure the outlier suppression policy. For details about the policy-specific configuration, see the corresponding algorithm document, for example, [Standing High Tuning Algorithm](../../algorithms_instruction/standing_high.md).

#### template - Basic Quantization Configuration

**Function**: Defines the basic configuration of quantization, including the quantization scheduler, processor, saver, and dataset configuration. This configuration is the starting point of tuning. The selection of basic configuration affects the number of tuning iterations to some extent.

**Configuration protocol**: The configuration protocol of the template field is the same as that of the `spec` field in the one-click quantization configuration protocol. For details, see [One-Click Quantization Configuration Protocol](../quick_quantization/configuration_protocols.md).

**Core fields**:

- **runner**: quantization scheduler type, which defines the scheduling mode of quantization (auto, layer_wise, dp_layer_wise, model_wise, etc.).
- **process**: processor list, which defines the processor configuration of quantization (linear_quant, Iterative Smooth, etc.).
- **save**: saver list, which defines the mode of saving quantization results (ascendv1_saver, etc.).
- **dataset**: calibration dataset configuration, which specifies the name of the calibration dataset file.

**Configuration example**:

```yaml
template:
  runner: auto
  process:
    - type: linear_quant
      qconfig:
        act:
          scope: per_tensor
          dtype: int8
          symmetric: false
          method: minmax
        weight:
          scope: per_channel
          dtype: int8
          symmetric: true
          method: minmax
        include: [ "*" ]
        exclude: [ ]
  save:
    - type: ascendv1_saver
      part_file_size: 4
  dataset: mix_calib.jsonl
```

#### metadata - Policy Metadata

**Function**: Defines the metadata of a policy, which is used to identify and classify quantization configurations.

**Field description**:

| Field| Description| Type| Description|
|--------|------|------|------|
| config_id | Configuration ID| string | Quantization configuration identifier|
| label | Label| object | Quantization configuration label information, including the quantization bit width and sparsity|

**Description of the label field**:

| Field| Description| Type| Description|
|--------|------|------|------|
| w_bit | Weight requantization bit width| int | Weight requantization bit width. For example, 8 indicates 8-bit quantization.|
| a_bit | Activation value quantization bit width| int | Activation value quantization bit width. For example, 8 indicates 8-bit quantization.|
| is_sparse | Sparsity| bool | Whether to perform sparse quantization|
| kv_cache | Quantize KV cache| bool | Whether to quantize the KV cache|

**Configuration example**:

```yaml
metadata:
  config_id: standing_high
  label:
    w_bit: 8
    a_bit: 8
    is_sparse: false
    kv_cache: false
```

### evaluation - Evaluation Service Configuration

**Function**: Defines the configuration of model accuracy evaluation, including the evaluation service type, evaluation tool configuration, and inference engine configuration.

#### type - Evaluation service type

**Function**: Specifies the type of the evaluation service.

**Type**: `string`

**Value**: `service_oriented` (service-oriented evaluation, in which the model is started for evaluation in service-oriented mode)

#### demand - Accuracy requirement configuration

**Function**: Defines the accuracy requirements for model accuracy evaluation, including the dataset, target accuracy, and tolerance.

**Field description**:

| Field| Description| Type| Description|
|--------|------|------|------|
| expectations | Expected accuracy list| list | List of accuracy requirements. Each element contains the dataset, target accuracy, and tolerance.|

**Description of the expectations field**:

| Field| Description| Type| Description|
|--------|------|------|------|
| dataset | Dataset name| string | Name of the dataset to be evaluated, such as gsm8k and aime25.|
| target | Target accuracy| float | Expected accuracy target, in percentage. For example, 83 indicates 83% accuracy.|
| tolerance | Tolerance| float | Allowed error range of the accuracy, in percentage. For example, 2 indicates that the error range is ±2%.|

**Configuration example**:

```yaml
# Accuracy requirements of a single dataset
demand:
  expectations:
    - dataset: gsm8k
      target: 83 # Target accuracy: 83%
      tolerance: 2 # Tolerance: ±2%

# Accuracy requirements of multiple datasets
demand:
  expectations:
    - dataset: gsm8k
      target: 83 # Target accuracy: 83%
      tolerance: 2 # Tolerance: ±2%
    - dataset: aime25
      target: 85 # Target accuracy: 85%
      tolerance: 1 # Tolerance: ±1%
    - dataset: bfcl-simple
      target: 80 # Target accuracy: 80%
      tolerance: 2 # Tolerance: ±2%
```

**Note**:
- Accuracy target setting: The accuracy data provided in this document is for reference only. Set the accuracy target based on the actual accuracy of the floating-point model. Theoretically, the accuracy of the quantized model cannot exceed that of the original floating-point model. Therefore, you are advised to set the accuracy target to a value slightly lower than or equal to that of the floating-point model.
- The accuracy requirements of multiple datasets can be configured. Different target accuracy and tolerance can be set for each dataset.

#### evaluation - Evaluation Tool Configuration

**Function**: Defines the configuration parameters of the evaluation tool.

**Core fields**:

- **type**: evaluation tool type. Currently, `aisbench` is supported.
- **precheck**: (Optional) pre-check configuration before formal evaluation.
- **aisbench**: detailed configuration parameters of the AISbench evaluation tool.
- **datasets**: dataset configuration, which defines the datasets to be evaluated and their configurations.
- **host**: service host address.
- **port**: service port.
- **served_model_name**: name of the service-oriented model.

**Configuration example**:

```yaml
evaluation:
  type: aisbench
  aisbench:
    binary: ais_bench
    mode: all
    timeout: 7200
    request_rate: 1.0
    retry: 2
    batch_size: 32
    max_out_len: 512
    trust_remote_code: false
    pred_postprocessor: extract_non_reasoning_content
    generation_kwargs:
      temperature: 0.5
      top_k: 10
      top_p: 0.9
      seed: null
      repetition_penalty: 1.03
    model_meta:
      base_name: vllm_api_general_chat
      subdir: vllm_api
      abbr: vllm-api-general-chat
      attr: service
    default_metric_keys:
      - final_accuracy
      - accuracy
      - score
  datasets:
    gsm8k:
      config_name: "gsm8k_gen_0_shot_cot_str"
      mode: all
    aime25:
      config_name: "aime2025_gen_0_shot_chat_prompt"
      mode: all
    bfcl-simple:
      config_name: "BFCL_gen_simple"
      mode: all
  host: localhost
  port: 1234
  served_model_name: served_model_name
```

**Description of the datasets field**:

This field specifies the fields corresponding to different datasets in the AISbench service that is started for evaluation. In the current example, only three datasets (gsm8k, aime25, and bfcl-simple) are supported. You can add more supported datasets by referring to the https://gitee.com/aisbench/benchmark. The `config_name` (configuration name in AISbench) and `mode` (evaluation mode) fields must be configured for each dataset.

**aisbench field description**: For details about the parameter configuration of the AISbench evaluation tool, see the https://gitee.com/aisbench/benchmark.

##### (Optional) precheck - precheck configuration

**Function**: Defines the precheck configuration before the formal evaluation. It is used to pre-verify the quantized model before each model evaluation iteration.

**Type**: `list`

**Description**: precheck is a list. Each element is a precheck rule configuration, including the `type` field, which is used to specify the precheck type. If precheck is configured and is not an empty list, the system performs the precheck before the formal evaluation.

**Supported precheck types**:

1. **expected_answer** - expected answer verification

**expected_answer** - expected answer verification

**Function**: Checks whether the model output contains the expected answer.

**Field description**:

| Field| Description| Type| Description|
|--------|------|------|------|
| type | Precheck type| string | Fixed value: `expected_answer`|
| test_cases | Test case list| list | Test case list, in the key-value pair format (question: answer). If this parameter is not set, a test case ("What is 2+2?": "4") is used by default.|
| max_tokens | Maximum number of tokens| int | Optional. The default value is 512.|
| timeout | Timeout Duration| float | Optional. The default value is 60.0 (s).|

**test_cases field description**:

`test_cases` uses the dictionary format (key-value pair). The key is the question, and the value is the answer.

```yaml
test_cases:
  - "What is 2+2?": ["4", "four"] # The expected response contains "4" or "four".
  - "What is the capital of China?": "Beijing" # The expected response contains "Beijing".
```

**Format description**:
- Key (question): string, test message
- Value (answer): string or string list.
  - String: For example, `"4"` indicates that the expected response contains "4".
  - String list: For example, `["4", "four"]` indicates that the expected response contains either "4" or "four".

**Configuration example**:

```yaml
precheck:
- type: expected_answer
  test_cases:
    - "What is 2+2?": ["4", "four"]
    - "What is the capital of China?": "Beijing"
  max_tokens: 1024
  timeout: 60.0
```

**Note:**
- The precheck function is executed before each iteration of model evaluation (after the service is started). The system executes all configured precheck rules in sequence. If any precheck fails, the system skips the formal evaluation of the current iteration, returns the result with all zeros in the dataset, and directly starts the next iteration.
- The purpose of precheck is to quickly detect obvious problems and avoid wasting time on complete evaluation. If all prechecks are passed, the system continues to perform the formal accuracy evaluation.
- **Only English Q&A is supported**: Currently, the precheck function supports only English Q&A. The test message and expected answer must be in English.
- If the `precheck` field is not configured or is set to an empty list, the precheck is skipped and the formal evaluation is directly performed.

#### inference_engine: inference engine configuration

**Function**: Defines the configuration parameters of the inference engine, which are used to start the quantized model as a service.

**Core fields**:

- **type**: inference engine type. Currently, `vllm-ascend` is supported.
- **entrypoint**: service entry point
- **env_vars**: environment variable configuration
- **served_model_name**: name of the service model
- **host**: service host address
- **port**: service port
- **health_check_endpoint**: health check endpoint, which is used to check whether the vLLM-Ascend can properly start the model. The value is fixed to `/v1/models`.
- **startup_timeout**: startup timeout interval
- **args**: startup parameters of the inference engine.

**Detailed parameter description**: For details about the parameter configuration of the vLLM-Ascend inference engine, see the https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/user_guide/configuration/index.html.

**Note**: The parameters required for starting services may vary depending on the model. You need to adjust the service parameters based on the actual model. For example, different models may require different parameters such as `max-model-len` and `tensor-parallel-size`.

**Configuration example**:

```yaml
inference_engine:
  type: vllm-ascend
  entrypoint: vllm.entrypoints.openai.api_server
  env_vars:
    HCCL_BUFFSIZE: 1024
    VLLM_VERSION: 0.11.0
    ASCEND_RT_VISIBLE_DEVICES: 0
  served_model_name: served_model_name
  host: localhost
  port: 1234
  health_check_endpoint: /v1/models
  startup_timeout: 600
  args:
    enforce-eager: true
    served-model-name: served_model_name
    trust-remote-code: true
    tensor-parallel-size: 1
    data-parallel-size: 1
    quantization: ascend
    enable-prefix-caching: false
    max-model-len: 8192
    max-num-batched-tokens: 8192
    gpu-memory-utilization: 0.9
    additional_config:
      ascend_scheduler_config:
        enable: true
      enable_weight_nz_layout: true
```

## Configuration Example

For details about the complete configuration example of automatic tuning, see:

- standing_high tuning policy configuration: [standing_high.yaml](./example/standing_high.yaml)
