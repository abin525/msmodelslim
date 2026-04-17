# Automatic Tuning Configuration Protocol

## Overview

### Introduction to Configuration Protocols

The automatic tuning configuration protocol uses a hierarchical structure. The top layer contains two core fields.

- **strategy**: tuning strategy configuration, which defines the quantization configuration generation strategy and basic quantization configuration.
- **evaluation**: evaluation service configuration, which defines the model accuracy evaluation method and parameters related to the startup of the quantized model as a service.

### Configuration File Location

You need to customize the tuning configuration file. For details, see the configuration file format in the `docs/zh/feature_guide/auto_tuning/example` directory.

## Basic Configuration Protocol for Automatic Tuning

### Basic configuration structure

```yaml
strategy:
  type: <strategy_type> # tuning strategy type, for example, standing_high.
  # Configuration specific to the strategy. Different strategy types have different configuration fields.
  # For details, see the corresponding algorithm document, for example, [Standing High Tuning Algorithm](../../quantization_algorithms/auto_tuning_strategies/standing_high.md).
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
      # Pre-check configuration list. Each element contains the type field (garbled_text or expected_answer).
    # Configuration of other evaluation tools
  inference_engine:
    # Inference engine configuration
```

## Detailed description of configuration fields

### strategy: tuning strategy configuration

**Function**: Defines the tuning strategy type, parameters, and basic quantization configuration.

#### type: strategy type

**Function**: Specifies the type of the tuning algorithm. Different strategy types correspond to different tuning algorithms.

**Type**: `string`

**Value range**: The value is determined by the implemented tuning strategy, for example, `standing_high`. For details about the algorithm, see the [Standing High Tuning Algorithm](../../quantization_algorithms/auto_tuning_strategies/standing_high.md).

#### Policy-specific configuration fields

Different tuning strategies may have different specific configuration fields. For example, the `standing_high` strategy contains the `anti_outlier_strategies` field, which is used to configure the outlier suppression strategy. For details about the policy-specific configuration, see the corresponding algorithm document, for example, the [Standing High Tuning Algorithm](../../quantization_algorithms/auto_tuning_strategies/standing_high.md).

#### template - Basic Quantization Configuration

**Function**: Defines the basic configuration of quantization, including the quantization scheduler, processor, saver, and dataset configuration. This configuration is the starting point of tuning. The selection of basic configuration affects the number of tuning iterations to some extent.

**Configuration protocol**: The configuration protocol of the template field is the same as that of the `spec` field in the one-click quantization configuration protocol. For details, see [One-Click Quantization Configuration Protocol Description](../quick_quantization_v1/usage.md#quantization-configuration-protocol-description).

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

| Field| Description| Type| Mandatory/Optional| Description|
|--------|------|------|----------|------|
| config_id | Configuration ID| string | No| Quantization configuration identifier. Default value: `"Unknown"`|
| label | Label| object | No| Quantization configuration label, including the quantization bit width and sparsity. Default value: `{}`|

**Description of the label field**:

| Field| Description| Type| Description|
|--------|------|------|------|
| w_bit | Weight requantization bit width| int | Number of bits for weight requantization. For example, 8 indicates 8-bit quantization.|
| a_bit | Quantization bit width of activation values| int | Number of bits for activation value quantization. For example, 8 indicates 8-bit quantization.|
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

**Core fields**:

| Field| Description| Type| Mandatory/Optional| Description|
|--------|------|------|----------|------|
| type | Evaluation service type| string | Yes| Currently, `service_oriented` is supported (service-oriented evaluation, in which the model is started in service-oriented mode for evaluation).|
| demand | Accuracy requirement configuration| object | Yes| Defines the accuracy requirements for model accuracy evaluation, including the dataset, target accuracy, and tolerance.|
| evaluation | Evaluation tool configuration| object | Yes| Defines the configuration parameters of the evaluation tool.|
| inference_engine | Inference engine configuration| object | Yes| Defines the configuration parameters of the inference engine, which is used to start the quantized model as a service.|

#### type: evaluation service type

**Description**: Specifies the type of the evaluation service.

**Type**: `string`

**Value**: `service_oriented` (service-oriented evaluation, in which the model is started as a service for evaluation)

#### demand: accuracy requirement configuration

**Description**: Defines the accuracy requirements for model accuracy evaluation, including the dataset, target accuracy, and tolerance.

**Field description**:

| Field| Description| Type| Mandatory/Optional| Description|
|--------|------|------|----------|------|
| expectations | Accuracy expectation list| list | Yes| List of accuracy requirements. Each element contains the dataset, target accuracy, and tolerance. At least one element must be included.|

**Field description of the expectations field**:

| Field| Description| Type| Mandatory/Optional| Description|
|--------|------|------|----------|------|
| dataset | Specifies the dataset to be evaluated.| string | Yes| Dataset name, which must be the name of the dataset configured in evaluation.evaluation.datasets.|
| target | Sets the target accuracy.| float | Yes| Expected target accuracy, which must be greater than 0.|
| tolerance | Sets the accuracy tolerance.| float | Yes| Allowed error range of the accuracy, which must be greater than or equal to 0.|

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
- **Accuracy unit description**: The accuracy format returned by different datasets may vary. Some datasets return the accuracy in decimal format (for example, 0.0 to 1.0, where 0.83 indicates 83%), and some datasets return the accuracy in percentage (for example, 83 indicates 83%). The units of `target` and `tolerance` must be consistent with the accuracy format returned by the corresponding dataset. Set `target` and `tolerance` based on the accuracy format returned by the actual dataset of the evaluation tool.
- **Accuracy target setting description**: The accuracy data provided in this document is for reference only. You need to set the accuracy target based on the actual accuracy of the floating-point model. Theoretically, the accuracy of the quantized model is not higher than that of the original floating-point model. Therefore, you are advised to set the accuracy target to be slightly lower than or equal to that of the floating-point model.
- The accuracy requirements of multiple datasets can be configured. Different target accuracy and tolerance can be set for each dataset.

#### evaluation - Evaluation Tool Configuration

**Function**: Defines the configuration parameters of the evaluation tool.

**Core fields**:

| Field| Description| Type| Mandatory/Optional| Description|
|--------|------|------|----------|------|
| type | Evaluation tool type.| string | Yes| Currently, `aisbench` is supported.|
| precheck | Pre-check configuration| list | No| Defines the pre-check configuration before formal evaluation. An empty list indicates that the pre-check is skipped. Default value: `[]`|
| aisbench | AISBench evaluation tool configuration| object | Yes| Detailed configuration parameters of the AISBench evaluation tool.|
| datasets | Dataset configuration| dict | Yes| Dataset configuration, which defines the datasets to be evaluated and their configurations. The datasets must contain at least all the datasets specified in `demand.expectations`.|
| host | Service host address| string | No| Service host address. Default value: `"localhost"`|
| port | Server port| int | No| Service port. The value ranges from 1 to 65535. Default value: `1234`|
| served_model_name | Service-oriented model name| string | No| Service-oriented model name, which is a non-empty string. Default value: `"served_model_name"`|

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

**datasets field description**:

This field specifies the fields of the AISbench service that are used to start the evaluation service and correspond to different dataset fields. In the current example, only three datasets (gsm8k, aime25, and bfcl-simple) are supported. You can add more supported datasets by referring to the https://ais-bench-benchmark.readthedocs.io/zh-cn/latest/base_tutorials/all_params/datasets.html.

The configuration fields of each dataset are described as follows:

| Field| Description| Type| Required/Optional| Description|
|--------|------|------|----------|------|
| config_name | Specifies the configuration name in AISBench.| string | Yes| Configuration name of the dataset in AISBench. The value is a non-empty string.|
| mode | Sets the evaluation mode of the dataset.| string | No| Evaluation mode. An empty string indicates that the global mode is used. Default value: `""`|
| request_rate | Sets the request rate of the dataset.| float | No| Request rate. The value 0.0 indicates that the global default value is used. The value must be greater than or equal to 0. Default value: `0.0`|
| max_out_len | Sets the maximum output length of the dataset.| int | No| Maximum output length. The value None indicates that the global default value is used. If this parameter is specified, the value must be greater than 0. Default value: `None`|
| returns_tool_calls | Controls whether to return the tool invocation.| bool | No| Whether to return the tool invocation. The value None indicates that this field is not written. Default value: `None`|
| api_chat_type | Specifies the API Chat type used by the dataset.| string | No| API Chat type. The value is a non-empty string. Default value: `"VLLMCustomAPIChat"`|
| chat_template_kwargs | Sets additional parameters of chat_template.| dict | No| Additional parameters of chat_template. Default value: `{}`|
| extra_args | Adds additional command line parameters of the dataset.| list | No| List of additional command line parameters. Default value: `[]`|

**aisbench field description**:

Detailed configuration parameters of the AISBench evaluation tool:

| Field| Description| Type| Required/Optional| Description|
|--------|------|------|----------|------|
| binary | Specifies the aisbench startup command.| string | No| Fixed value: `ais_bench`. Default value: `"ais_bench"`|
| mode | Sets the evaluation mode.| string | No| Evaluation mode. Default value: `"all"`|
| timeout | Sets the command execution timeout interval.| int | No| Timeout interval (in seconds), which must be greater than 0. Default value: `7200` (2 hours)|
| cleanup_model_config | Controls whether to clear the model configuration.| bool | No| Whether to clear the generated model configuration file. Default value: `true`|
| model_meta | Sets the model metadata.| object | No| Model configuration metadata. For details, see the following description. Default value: `ModelConfigMeta()`|
| request_rate | Sets the default request rate.| float | No| Default request rate, which must be greater than 0. Default value: `1.0`|
| pred_postprocessor | Specifies the post-prediction processor.| string | No| Name of the post-prediction processor. Default value: `"extract_non_reasoning_content"`|
| retry | Sets the number of request retries.| int | No| Number of request retries, which must be greater than or equal to 0. Default value: `2`|
| batch_size | Sets the batch size.| int | No| Batch size, which must be greater than 0. Default value: `1`|
| max_out_len | Sets the maximum output length.| int | No| Maximum output length, which must be greater than 0. Default value: `512`|
| trust_remote_code | Controls whether to trust remote code.| bool | No| Whether to trust remote code. Default value: `false`|
| generation_kwargs | Sets the generation parameters.| dict | No| Dictionary of generation parameter configurations. Default value: `{}`|
| extra_args | Adds additional command line parameters.| list | No| List of additional command line parameters. Default value: `[]`|
| log_dir | Specifies the log directory path.| string | No| Log directory path. An empty string indicates that the default path is used. Default value: `""`|

**Description of the model_meta field**:

| Field| Description| Type| Mandatory/Optional| Description|
|--------|------|------|----------|------|
| directory | Specifies the path of the model configuration directory.| string | No| Explicit path of the model configuration directory. An empty string indicates that the default path is used. Default value: `""`|
| subdir | Specifies the model configuration subdirectory.| string | No| Model configuration subdirectory. Default value: `"vllm_api"`|
| base_name | Specifies the model configuration base name.| string | No| Base name of the model configuration. Default value: `"vllm_api_general_chat"`|
| name_suffix | Specifies the suffix of the model configuration name.| string | No| Suffix of the model configuration name. The value 'auto' indicates that the suffix is automatically generated. Default value: `"auto"`|
| abbr | Specifies the model configuration abbreviation.| string | No| Model configuration abbreviation. Default value: `"vllm-api-general-chat"`|
| attr | Specifies the model configuration attribute.| string | No| Model configuration attribute. Default value: `"service"`|

**Note**: Most of the preceding parameters are obtained from the AISBench command line parameters and service-oriented inference backend parameters. For details, see https://ais-bench-benchmark.readthedocs.io/zh-cn/latest/base_tutorials/all_params/index.html.

##### precheck - (Optional) Pre-check configuration

**Function**: Defines the pre-check configuration before the formal evaluation, which is used to pre-verify the quantized model before each model evaluation iteration.

**Type**: `list`

**Description**: precheck is a list. Each element is a pre-check rule configuration, including the `type` field, which is used to specify the pre-check type. If precheck is configured and is not an empty list, the system performs the pre-check before the formal evaluation.

**Supported pre-check types**:

1. **expected_answer** - Verification of the expected answer

**expected_answer** - Verification of the expected answer

**Function**: Checks whether the model output contains the expected answer.

**Field description**:

| Field| Description| Type| Mandatory/Optional| Description|
|--------|------|------|----------|------|
| type | Specifies the pre-check type.| string | Yes| Fixed value: `expected_answer`.|
| test_cases | Configuration test case list| list | No| List of test cases, in the key-value pair format (question: answer). If this parameter is not set, a test case ("What is 2+2?": "4") is used by default. Default value: `[{"What is 2+2?": "4"}]`|
| max_tokens | Sets the maximum number of tokens.| int | No| The value must be greater than 0. Default value: `512`|
| timeout | Sets the timeout interval.| float | No| Timeout interval (in seconds). The value must be greater than 0. Default value: `60.0`|

**Description of the test_cases field**:

`test_cases` is in the dictionary format (key-value pair). The key is the question, and the value is the answer.

```yaml
test_cases:
  - "What is 2+2?": ["4", "four"] # The expected response contains "4" or "four".
  - "What is the capital of China?": "Beijing" # The expected response contains "Beijing".
```

**Format description**:
- Key (question): a string, indicating the test message.
- Value (answer): a string or a string list.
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
- The precheck function is executed before each iteration of model evaluation (after the service is started). The system executes all configured precheck rules in sequence. If any precheck fails, the system skips the formal evaluation of this iteration, returns the result with all zeros in the dataset, and directly starts the next iteration.
- The purpose of precheck is to quickly detect obvious problems and avoid wasting time on a complete evaluation. If all prechecks are passed, the system continues to perform the formal accuracy evaluation.
- **Only English Q&A is supported**: Currently, the precheck function supports only English Q&A. The test message and expected answer must be in English.
- If the `precheck` field is not configured or is set to an empty list, the precheck is skipped and the formal evaluation is directly performed.

#### inference_engine: inference engine configuration

**Function**: Defines the configuration parameters of the inference engine, which are used to start the quantized model as a service.

**Field description**:

| Field| Description| Type| Mandatory/Optional| Description|
|--------|------|------|----------|------|
| type | Inference engine type.| string | Yes| Currently, only `vllm-ascend` is supported.|
| entrypoint | Service entry point.| string | No| Service entry point, which is a non-empty string. Default value: `"vllm.entrypoints.openai.api_server"`|
| env_vars | Environment variable configuration.| dict | No| Environment variable. Default value: `{}`|
| served_model_name | Serving model name.| string | No| Serving model name, which is a non-empty string. Default value: `"served_model_name"`|
| host | Service host address.| string | No| Service host address. Default value: `"localhost"`|
| port | Service port.| int | No| Service port. The value ranges from 1 to 65535. Default value: `1234`|
| health_check_endpoint | Health check endpoint.| string | No| Health check endpoint, which is used to check whether vLLM-Ascend can properly start the model. The value must start with `/`. Default value: `"/v1/models"`|
| startup_timeout | Sets the startup timeout interval.| int | No| Startup timeout interval (s). The value must be greater than 0. Default value: `600`|
| args | Sets the inference engine startup parameters.| dict | No| Inference engine startup parameters, which are used to add other vllm-ascend parameter configurations. Default value: `{}`|

**Note**: The parameters required for starting services may vary depending on the model. You need to adjust the service parameters based on the actual model. You can refer to the vLLM-Ascend tutorial (https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/tutorials/index.html) to adapt the parameter configuration to different models. You can add startup parameters in `args` and environment variables in `env_vars`.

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

- Configuration of the standing_high tuning policy: [standing_high.yaml](./example/standing_high.yaml)
