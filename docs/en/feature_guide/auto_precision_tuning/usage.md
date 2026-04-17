---
toc_depth: 3
---
# Automatic Tuning Instructions

## Function

The automatic tuning function is intended for users who need to precisely control the accuracy of a quantized model. It helps users find a quantization scheme that meets the accuracy requirements by automatically searching for and evaluating quantization configurations. This function automatically tries different quantization configurations based on the specified accuracy requirements, verifies the accuracy of the quantized model through the evaluation service, and finally outputs a quantized model that meets the requirements.

## Tool usage description

### Dependencies

Before using the automatic tuning function, you need to install the following tools:

1. **vLLM-Ascend**: used to start the quantized model as a service. When evaluating the accuracy of a quantized model, the automatic tuning function uses vLLM-Ascend to start the quantized model as a service. You are advised to use the official image for installation. For details, see the https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/installation.html installation guide.
2. **AISbench**: used to test the quantized model. The automatic tuning function uses [AISbench](https://github.com/AISBench/benchmark) to evaluate and test the accuracy of the quantized model. After the installation is complete, you also need to prepare the corresponding dataset by referring to the AISbench guide.

Ensure that the preceding tools have been correctly installed and configured. Otherwise, the automatic tuning function cannot properly evaluate the model.

### Supported models

**Important**: Before using the automatic tuning function, ensure that the model you are using is supported. The following conditions must be met:

1. **Quantization tool support**: The model must be in the supported model list of the quantization tool. You can check whether the model is supported by viewing the `[ModelAdapter]` in the [config/config.ini](https://gitcode.com/Ascend/msmodelslim/blob/master/config/config.ini), which contains the supported model adapters and their supported model names. If the model is not in the supported model list, you need to adapt the model and implement the corresponding model APIs before using the automatic tuning function.
2. **vLLM-Ascend support**: The model must be supported by vLLM-Ascend, so that the quantized model can be started as a service. Check whether vLLM-Ascend supports the service-based startup of the quantized model.
3. **Transformers version compatibility**: The quantization tool and inference engine (vLLM-Ascend) have their own requirements on the `transformers` version. Ensure that the version in the current environment meets the requirements of both the quantization tool and inference engine. If the `transformers` version required by the quantization tool is different from that required by the inference engine, and **there is no transformers version that can meet the requirements of both the quantization tool and inference engine**, the automatic tuning service cannot be started in the current environment. Before using the tool, check whether the `transformers` version in the current environment is compatible with the requirements of both the quantization tool and inference engine. For details, see the `[ModelAdapterDependencies]` configuration item in [config/config.ini](https://gitcode.com/Ascend/msmodelslim/blob/master/config/config.ini) for the version requirements of the quantization tool and see the Dependencies section in the vLLM-Ascend release notes (https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/user_guide/release_notes.html#id5) for the version requirements of the inference engine.
4. **Standalone service**: Currently, the automatic tuning service cannot be deployed across servers. For ultra-large models that require cross-server deployment to start services, the automatic tuning function is unavailable.

### Startup Command

The automatic tuning function is started using commands. After the msModelSlim tool and the preceding prerequisites are correctly installed, you can run the following command to start the function:

``` bash
msmodelslim tune [ARGS]
```

For example, to use the automatic tuning function to tune the Qwen3-32B model, run the following command: In the preceding command, `${MODEL_PATH}` indicates the path of the original floating-point weights of Qwen3-32B, `${SAVE_PATH}` indicates the user-defined path for saving the tuning result, and `${CONFIG}` indicates the path of the tuning configuration file.

``` bash
msmodelslim tune --model_path ${MODEL_PATH} --save_path ${SAVE_PATH} --config ${CONFIG} --device npu --model_type Qwen3-32B --trust_remote_code True
```

**Recommendation**: To save the final quantization configuration YAML to the practice library when the accuracy meets the requirements, you are advised to set the environment variable `MSMODELSLIM_CUSTOM_PRACTICE_REPO`. Example:

``` bash
export MSMODELSLIM_CUSTOM_PRACTICE_REPO=/path/to/your/practice/repo
msmodelslim tune --model_path ${MODEL_PATH} --save_path ${SAVE_PATH} --config ${CONFIG} --device npu --model_type Qwen3-32B --trust_remote_code True
```

**Resuming from interruption**: If the tuning process is interrupted unexpectedly (due to system faults or manual stop), the system automatically checks whether there is a historical accuracy cache in the `save_path/history` directory. If the accuracy cache is detected, the system will start iteration from the beginning when it is restarted, but reuse the evaluation results of the quantization configurations that have been evaluated in the accuracy cache. This avoids repeated evaluation of the same configurations. You only need to run the tuning command again with the same `save_path`.

**Important notes**:

- The automatic recovery function requires that the `save_path` be the same as that when the tuning was interrupted, and that the `save_path/history` directory contains valid historical accuracy cache. If the historical accuracy cache does not exist or is invalid, the system starts tuning from the beginning.
- **Conditions for reusing the accuracy cache**: The system reuses the evaluation result in the historical accuracy cache only when both of the following conditions are met:
  1. **Consistent evaluation configurations**: The evaluation configurations (including the evaluation dataset, evaluation task, and evaluation parameters) in the tuning configuration file are the same as those in the historical records.
  2. **Consistent quantization configurations**: The quantization configuration generated in the current iteration is the same as that in the historical records.
- If there is any difference in the evaluation or quantization configurations, the system will perform quantization, service startup, and accuracy evaluation again, and will not reuse the historical results.

After you run the command, the system automatically attempts to use different quantization configurations based on the accuracy requirements specified in the configuration file, and evaluates the quantized model until a quantization solution that meets the accuracy requirements is found or the maximum number of iterations or timeout interval is reached.

## API Description

``` bash
#Global command line
msmodelslim tune --model_path ${MODEL_PATH} --save_path ${SAVE_PATH} --config ${CONFIG} --device ${DEVICE} --model_type ${MODEL_TYPE} --timeout ${TIMEOUT} --trust_remote_code ${TRUST_REMOTE_CODE}
```

| Parameter             | Description       | Optional             | Scope                                                                                  |
|-------------------|-----------|-------------------|--------------------------------------------------------------------------------------|
| model_path        | Model path.     | Yes               | Type: str                                                                              |
| save_path         | Path for saving the tuning result. | Yes               | Type: str                                                                              |
| config            | Path of the tuning configuration file. | Yes               | 1. Type: str<br>2. The path must be a complete file path.<br>3. The configuration file is in YAML format. You need to customize the configuration file. For details, see the configuration file format in the `msmodelslim/lab_practice/auto_tuning` directory.|
| device            | Quantization device.     | No               | 1. Type: str<br>2. Reference value: 'npu', 'npu:0,1,2,3', 'cpu'<br>3. The default value is "npu" (single device).<br>4. If multiple devices are specified (for example, 'npu:0,1,2,3'), the system starts DP layer-wise quantization. Check whether the configured algorithm supports distributed execution.|
| model_type        | Model      | No               | 1. Type: str<br>2. The default value is "default".<br>3. The value is case sensitive. For details, see the [foundation model support matrix](../../model_support/foundation_model_support_matrix.md).|
| timeout           | Tuning timeout interval   | No               | 1. Type: str<br>2. Format: `<Number of days>D`, `<Number of hours>H`, or `<Number of days>D<Number of hours>H`<br>3. Example: '1D', '2H', or '3D4H'<br>4. Default value: None (no timeout limit)|
| trust_remote_code | Whether to trust custom code| No               | 1. Type: bool. The default value is False.<br>2. Ensure the security of the loaded custom code file. Setting this parameter to True may cause security risks.                         |
| h, help           | Help information about command line parameters| No               |               -            |

**NOTE**

1. **Model support**: Before using the automatic tuning function, ensure that the model is in the support list. You can check whether the model is supported by viewing the `ModelAdapter` in the `msmodelslim/config/config.ini` file. If the model is not supported, you need to adapt the model first.

2. **Custom configuration file**: You need to customize a configuration file in YAML format. You can customize the configuration file by referring to the configuration file format in the `msmodelslim/lab_practice/auto_tuning` directory. For details about the configuration file, see the [automatic tuning configuration protocols](configuration_protocols.md). The accuracy target setting and service-oriented parameter configuration of different models need to be modified in the configuration file.

3. To print the tuning run logs, you can set the following environment variables.

    | Environment Variable                       | Description                   | Optional| Scope            |
    |-----------------------------|-----------------------|------|----------------|
    | MSMODELSLIM_LOG_LEVEL       | Print logs of the same level and higher.           | No  | INFO (default), DEBUG|
    | MSMODELSLIM_CUSTOM_PRACTICE_REPO | Customizing the path for saving the configuration file of the best practice library| No  | Type: str. After this environment variable is set, the final quantization configuration YAML file is saved to the specified path when the accuracy meets the requirement. If this environment variable is not set, the quantization configuration can only be found in `save_path/history`.|

## Optimization Process Description

The working process of the automatic tuning function is as follows:

1. **Creating a model adapter**: Create a model adapter based on the specified model type to ensure that the specified model is supported.

2. **Initializing the tuning service**: Load the tuning plan based on the specified configuration file path and create a quantization configuration generator.

3. **Checking the history**: Automatically check whether there is a historical accuracy cache in the `save_path/history` directory. If the accuracy cache is detected, the system will attempt to reuse the historical evaluation result in subsequent iterations.

4. **Starting iterative tuning**: Record the tuning start time and timeout interval, and enter the iterative loop.

   Each iteration includes the following steps:
   - **Checking timeout**: Check whether the maximum iteration duration is exceeded at the beginning of each iteration. If the iteration times out, the iteration stops.
   - **Generating the quantization configuration YAML file**: Use the quantization configuration generator to generate the quantization configuration (in practice format, which is a YAML file). In the first iteration, pass None to generate the configuration based on the initial policy and accuracy requirement. In subsequent iterations, pass the previous accuracy evaluation result to generate a new configuration based on the evaluation result.
   - **Attempting to restore the history**: If there is a historical accuracy cache, the system attempts to restore the evaluation result of the current iteration from the accuracy cache. The matching condition is that **the quantization configuration and evaluation configuration must be completely the same**. If a completely matched evaluation result is found, the historical evaluation result is directly reused and the subsequent steps are skipped. Otherwise, the complete quantization and evaluation process is performed again.
   - **Quantizing the model**: If the result is not restored from the history, quantize the model based on the generated quantization configuration YAML file. The quantized weights are temporarily stored in the path specified by the user.
   - **Evaluating the model accuracy**: Use vLLM-Ascend to start the quantized model as a service. If the `precheck` field is configured and is not empty, a pre-check is performed before the formal evaluation (a test message is sent to check whether the model output meets the expectation. If the test fails, the evaluation is skipped). Then, use AISbench to evaluate and test the accuracy of the quantized model and generate accuracy metrics.
   - **Saving the tuning history**: Save the quantization configuration YAML file and accuracy metrics of the current iteration to the tuning history.
   - **Decide whether to continue**: Use the accuracy metric obtained from the evaluation as the input for the next iteration. If the policy determines that the accuracy meets the requirement, the StopIteration exception is thrown to stop the iteration. Otherwise, the next iteration continues.

5. **Stopping conditions**: The iteration stops when any of the following conditions is met:
   - The accuracy metric reaches the target accuracy specified by the user.
   - The maximum number of iterations is reached.
   - The maximum iteration duration is reached (specified by the `--timeout` parameter).

6. **Save the result**:
   - **Final YAML**: When the accuracy meets the requirement, if the environment variable `MSMODELSLIM_CUSTOM_PRACTICE_REPO` is set, the final quantization configuration YAML file that meets the accuracy requirement is saved to the path specified by the environment variable. Otherwise, the quantization configuration can be found only in the `save_path/history` directory. If the iteration stops because the maximum number of iterations is reached or the iteration times out, the result will not be saved to the best practice library.
   - **Final weights**: The quantization weights generated in the last iteration are saved to the path specified by the user.

**NOTE**

- The quantization weights generated in each iteration are saved to the `save_path/quant_model` directory and overwrite the weights of the previous iteration. The weights of the last iteration are retained.
- All iteration history (including the YAML configuration and accuracy metric of each iteration) is saved in the `save_path/history` directory. You can view the history to learn about the entire tuning process.

## Output Description

After the automatic tuning is complete, the following outputs are generated in the `save_path` directory:

### Quantized model weights

- **Path**: `save_path/quant_model`
- **Description**: The quantized model weight file generated in the last iteration is saved. The type of the saver is specified by the `save` field in the quantization configuration.

### Tuning history

- **Path**: `save_path/history`
- **Description**: The tuning history of all iterations is saved, including:
  - `history.yaml`: optimization history index file, which records the basic information (such as the configuration ID and accuracy metrics) of each iteration.
  - `accuracy.yaml`: accuracy cache file, which records the accuracy results of the evaluated evaluation configurations and quantization configurations. The accuracy results are reused during interruption recovery.
  - Quantization configuration YAML file for each iteration: a YAML file named after the configuration ID, which records the quantization configuration used in each iteration.

### vLLM service log

- **Path**: `save_path/vllm_server.log`
- **Description**: This file records the latest log information about the startup and running of the vLLM-Ascend service, including model loading, service startup, and inference request processing.

### AISBench evaluation log

- **Path**: `save_path/aisbench_logs`
- **Description**: This file stores the AISBench evaluation log file of each iteration, recording the evaluation process of each iteration.

### AISBench detailed output

- **Path**: `save_path/aisbench_output`
- **Description**: This file stores the detailed AISBench evaluation output of each iteration, including the evaluation task configuration, inference and evaluation logs, inference result, accuracy evaluation result, and summary report.

### Final quantization configuration YAML file

- **Path** (when the accuracy meets the requirement):
  - If the environment variable `MSMODELSLIM_CUSTOM_PRACTICE_REPO` is set, the file is saved to the path specified by the environment variable.
  - If the environment variable is not set, the file is saved in `save_path`.
- **Description**: When the accuracy meets the requirement, the system saves the final quantization configuration YAML file that meets the accuracy requirement to the specified path. The configuration file can be directly used for subsequent model quantization tasks. If the optimization stops due to the maximum number of iterations being reached or timeout, the final quantization configuration YAML file will not be saved to the best practice library.

## References

- **Configuration protocol**: For details about the optimization configuration file, see the [Automatic Tuning Configuration Protocol Description](configuration_protocols.md). For details about the complete configuration file example, see the configuration file in the [`msmodelslim/lab_practice/auto_tuning`](https://gitcode.com/Ascend/msmodelslim/tree/master/msmodelslim/lab_practice/auto_tuning) directory.
- **Optimization algorithms**: For details about the policies and algorithms supported by automatic tuning, see the following documents:
- [Standing High Tuning Algorithm](../../quantization_algorithms/auto_tuning_strategies/standing_high.md): an automatic tuning algorithm based on the unquantization layer selection and outlier suppression policy.
