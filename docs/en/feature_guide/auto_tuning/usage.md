# Automatic Tuning Instructions

## Function

The automatic tuning function is designed for users who need to precisely control the accuracy of quantized models. It helps users find a quantization scheme that meets accuracy requirements through automated search and evaluation of quantization configurations. This function automatically attempts different quantization configurations based on the specified accuracy requirements, verifies the accuracy of the quantized model through the evaluation service, and finally outputs a quantized model that meets the requirements.

## Tool usage description

### Dependencies

Before using the automatic tuning function, you need to install the following tools:

1. **vLLM-Ascend**: used to start the quantized model as a service. When evaluating the accuracy of the quantized model, the automatic tuning function uses vLLM-Ascend to start the quantized model as a service. You are advised to use the official image for installation. For details, see the https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/installation.html installation guide.
2. **AISBench**: used to test the quantized model. The automatic tuning function uses [AISbench](https://gitee.com/aisbench/benchmark) to evaluate and test the accuracy of the quantized model. **Supported version**: `AISBench-3.0-benchmark-20250930-master`. After the installation is complete, you need to prepare the corresponding dataset by referring to the AISBench guide.

Ensure that the preceding tools have been correctly installed and configured. Otherwise, the automatic tuning function cannot properly evaluate the model.

### Supported models

**Important**: Before using the automatic tuning function, ensure that the model you are using is supported. The following two conditions must be met:
1. **Quantization tool support**: The model must be in the supported model list of the quantization tool. You can check whether the model is supported by viewing the `ModelAdapter` in the `msmodelslim/config/config.ini` file, which contains the supported model adapters and their supported model names. If the model is not in the supported model list, you need to adapt the model and implement the corresponding model APIs before using the automatic tuning function.
2. **vLLM-Ascend support**: The model must be supported by vLLM-Ascend, so that the quantized model can be started as a service. Check whether vLLM-Ascend supports the service-based startup of the quantized model.

### Startup Command

The automatic tuning function is started using commands. After the msModelSlim tool and the preceding prerequisites are correctly installed, you can run the following command to start the tuning:

``` bash
msmodelslim tune [ARGS]
```

For example, to use the automatic tuning function to tune the Qwen3-32B model, run the following command: In the preceding command, `${MODEL_PATH}` indicates the path of the original floating-point weights of the Qwen3-32B model, `${SAVE_PATH}` indicates the user-defined path for saving the tuning result, and `${CONFIG}` indicates the path of the tuning configuration file.

``` bash
msmodelslim tune --model_path ${MODEL_PATH} --save_path ${SAVE_PATH} --config ${CONFIG} --device npu --model_type Qwen3-32B --trust_remote_code True
```

**Recommendation**: To save the final quantization configuration YAML file to the practice library when the accuracy meets the requirements, you are advised to set the environment variable `MSMODELSLIM_CUSTOM_PRACTICE_REPO`. Example:

``` bash
export MSMODELSLIM_CUSTOM_PRACTICE_REPO=/path/to/your/practice/repo
msmodelslim tune --model_path ${MODEL_PATH} --save_path ${SAVE_PATH} --config ${CONFIG} --device npu --model_type Qwen3-32B --trust_remote_code True
```

**Resuming from interruption**: If the tuning process is interrupted unexpectedly (for example, due to a system fault or manual stop), the system automatically checks whether the historical accuracy cache exists in the `save_path/history` directory. If the precision cache is detected, the system will restart the iteration from the beginning, but reuse the evaluation results of the quantization configurations that have been evaluated in the precision cache. This avoids repeated evaluation of the same configurations. You only need to run the tuning command again with the same `save_path`.

**Important notes**:
- The automatic recovery function requires that the `save_path` be the same as the path when the tuning is interrupted, and that there be a valid historical precision cache in the `save_path/history` directory. If the historical precision cache does not exist or is invalid, the system will start tuning from the beginning.
- **Conditions for reusing the precision cache**: The system reuses the evaluation results in the historical precision cache only when both of the following conditions are met:
  1. **The evaluation configurations are the same**: The evaluation field (including the evaluation dataset, evaluation task, and evaluation parameters) in the tuning configuration file is the same as that in the historical records.
  2. **The quantization configurations are the same**: The quantization configuration generated in the current iteration is the same as that in the historical records.
- If the evaluation or quantization configurations are different, the system will perform quantization, service startup, and accuracy evaluation again, and will not reuse the historical results.

After you run the command, the system automatically attempts to use different quantization configurations based on the accuracy requirements specified in the configuration file, and evaluates the quantized model until a quantization solution that meets the accuracy requirements is found or the maximum number of iterations or timeout interval is reached.

## API Description

``` bash
#Global command line
msmodelslim tune --model_path ${MODEL_PATH} --save_path ${SAVE_PATH} --config ${CONFIG} --device ${DEVICE} --model_type ${MODEL_TYPE} --timeout ${TIMEOUT} --trust_remote_code ${TRUST_REMOTE_CODE}
```

| Parameter             | Description       | Required             | Scope                                                                                  |
|-------------------|-----------|-------------------|--------------------------------------------------------------------------------------|
| model_path        | Model path.     | Yes               | Type: str                                                                              |
| save_path         | Path for saving the tuning result. | Yes               | Type: str                                                                              |
| config            | Path of the tuning configuration file. | Yes               | 1. Type: str<br>2. Configuration file path, which must be a complete file path.<br>3. The configuration file is in YAML format. You can customize the configuration file by referring to the configuration file format in the `msmodelslim/docs/Feature Guide/Auto Tuning/example` directory.|
| device            | Quantization device     | No               | 1. Type: str<br>2. Reference value: 'npu', 'npu:0,1,2,3', 'cpu'<br>3. The default value is "npu" (single device).<br>4. When multiple devices are specified (for example, 'npu:0,1,2,3'), the system performs DP layer-wise quantization. Check whether the configured algorithm supports distributed execution.|
| model_type        | Model      | No               | 1. Type: str<br>2. The default value is "default".<br>3. The value is case sensitive. For details, see the Foundation Model Support Matrix (../../foundation_model_support_matrix.md).|
| timeout           | Tuning timeout interval   | No               | 1. Type: str<br>2. Format: `<Number of days>D`, `<Number of hours>H`, or `<Number of days>D<Number of hours>H`<br>3. Example: '1D', '2H', or '3D4H'<br>4. Default value: None (no timeout limit)|
| trust_remote_code | Whether to trust the custom code| No               | 1. Type: bool. Default value: False<br>2. Ensure the security of the loaded custom code file. Setting this parameter to True may cause security risks.                         |
| h, help           | Help information about command line parameters| No               |               -            |

**NOTE**

1. **Model support**: Before using the auto tuning function, ensure that the model is in the support list. You can check whether the model is supported by viewing the `ModelAdapter` in the `msmodelslim/config/config.ini` file. If the model is not supported, you need to adapt the model first.

2. **Custom configuration file**: You need to customize the configuration file in YAML format. You can customize the configuration file by referring to the configuration file format in the `docs/zh/feature_guide/auto_tuning/example` directory. For details about the configuration file, see [Configuration Protocols for Automatic Tuning](configuration_protocols.md). The accuracy target setting and service-oriented parameter configuration of different models need to be modified in the configuration file.

3. To print tuning run logs, you can set the following environment variable.

    | Environment Variable                       | Description                   | Optional| Scope            |
    |-----------------------------|-----------------------|------|----------------|
    | MSMODELSLIM_LOG_LEVEL       | Print logs of the same level and higher.           | No  | INFO (default), DEBUG|
    | MSMODELSLIM_CUSTOM_PRACTICE_REPO | Customized path for saving the configuration file of the best practice library.| No  | Type: str. After this environment variable is set, the final quantization configuration YAML file is saved to the specified path when the accuracy meets the requirement. If this environment variable is not set, the quantization configuration can be found only in `save_path/history`.|

## Tuning Process Description

The working process of the automatic tuning function is as follows:

1. **Creating a model adapter**: Create a model adapter based on the specified model type to ensure that the specified model is supported.

2. **Initializing the tuning service**: Load the tuning plan based on the specified configuration file path and create a quantization configuration generator.

3. **Checking the historical records**: Automatically check whether the historical accuracy cache exists in the `save_path/history` directory. If the accuracy cache is detected, the system will try to reuse the historical evaluation result in subsequent iterations.

4. **Starting iterative tuning**: Record the tuning start time and timeout interval, and enter the iterative loop.

   Each iteration includes the following steps:
   - **Checking timeout**: Check whether the maximum iteration duration is exceeded at the beginning of each iteration. If the iteration times out, the iteration stops.
   - **Generating the quantization configuration YAML file**: Use the quantization configuration generator to generate the quantization configuration (in practice format, which is a YAML file). In the first iteration, pass None to generate the configuration based on the initial policy and accuracy requirement. In subsequent iterations, pass the previous accuracy evaluation result to generate a new configuration based on the evaluation result.
   - **Attempting to restore the history**: If there is a historical accuracy cache, the system attempts to restore the evaluation result of the current iteration from the accuracy cache. The matching condition is that **the quantization configuration and evaluation configuration must be exactly the same**. If a fully matched evaluation result is found, the historical evaluation result is directly reused and the subsequent steps are skipped. Otherwise, the complete quantization and evaluation process is performed again.
   - **Quantizing the model**: If the result is not restored from the history, quantize the model based on the generated quantization configuration YAML file and temporarily save the quantized weights to the specified path.
   - **Model accuracy evaluation**: Use vLLM-Ascend to start the quantized model as a service. If the `precheck` field is configured and is not empty, a pre-check is performed before the formal evaluation. (A test message is sent to check whether the model output meets the expectation. If the test fails, the evaluation is skipped.) Then, AISbench is used to evaluate and test the accuracy of the quantized model and generate accuracy metrics.
   - **Saving the tuning history**: Save the quantization configuration YAML file and accuracy metrics of the current iteration to the tuning history.
   - **Determining whether to continue**: Use the accuracy metrics obtained from the evaluation as the input for the next iteration. If the policy determines that the accuracy meets the requirement, the StopIteration exception is thrown to stop the iteration. Otherwise, the next iteration continues.

5. **Stopping conditions**: The iteration stops when any of the following conditions is met:
   - The accuracy metrics reach the target accuracy specified by the user.
   - The maximum number of iterations is reached.
   - The maximum iteration duration is reached (specified by the `--timeout` parameter).

6. **Saving results**:
   - **Final YAML file**: When the accuracy meets the requirement, if the environment variable `MSMODELSLIM_CUSTOM_PRACTICE_REPO` is set, the final quantization configuration YAML file that meets the accuracy requirement is saved to the path specified by the environment variable. If the environment variable is not set, the quantization configuration can be found only in the `save_path/history` directory. If the iteration stops because the maximum number of iterations is reached or the iteration times out, the result will not be saved to the best practice library.
   - **Final weights**: The quantization weights generated in the last iteration are saved to the path specified by the user.

**NOTE**
- The quantization weights generated in each iteration are saved to `save_path/quant_model` and overwrite the weights of the previous iteration. The weights of the last iteration are retained.
- The historical records of all iterations (including the YAML configuration and accuracy metrics of each iteration) are saved in the `save_path/history` directory. You can view the historical records to learn about the entire tuning process.

## Output Description

After the automatic tuning is complete, the following outputs are generated in the `save_path` directory:

### Quantized model weights

- **Path**: `save_path/quant_model`
- **Description**: Saves the quantized model weight file generated in the last iteration. The type of the saver is specified by the `save` field in the quantization configuration.

### Optimization history

- **Path**: `save_path/history`
- **Description**: Saves the optimization history of all iterations, including:
  - `history.yaml`: optimization history index file, which records the basic information (such as the configuration ID and accuracy metrics) of each iteration.
  - `accuracy.yaml`: accuracy cache file, which records the accuracy results of the evaluated configurations and quantization configurations. This file is used to reuse the evaluation results during interruption recovery.
  - Quantization configuration YAML file of each iteration: a YAML file named after the configuration ID, which records the quantization configuration used in each iteration.

### vLLM service logs

- **Path**: `save_path/vllm_server.log`
- **Description**: Logs the latest startup and running process of the vLLM-Ascend service, including model loading, service startup, and inference request processing.

### AISBench evaluation logs

- **Path**: `save_path/aisbench_logs`
- **Description**: Saves the AISBench evaluation log file of each iteration, which records the evaluation process of each iteration.

### AISBench detailed output

- **Path**: `save_path/aisbench_output`
- **Description**: Saves the detailed AISBench evaluation output of each iteration, including the evaluation task configuration, inference and evaluation logs, inference results, accuracy evaluation results, and summary report.

### Final quantization configuration YAML file

- **Path** (when the accuracy meets the requirement):
  - If the environment variable `MSMODELSLIM_CUSTOM_PRACTICE_REPO` is set, the file is saved to the path specified by the environment variable.
  - If the environment variable is not set, the file is saved to `save_path`.
- **Description**: When the accuracy meets the requirement, the system saves the final quantization configuration YAML file that meets the accuracy requirement to the specified path. The configuration file can be directly used for subsequent model quantization tasks. If the training stops due to the maximum number of iterations being reached or timeout, the final quantization configuration YAML file will not be saved to the best practice library.

## References

- **Configuration protocol**: For details about the tuning configuration file, see the [configuration protocol description](configuration_protocols.md). For details about the complete configuration file example, see the configuration file in the [example](./example/) directory.
- **Tuning algorithm**: For details about the policies and algorithms supported by automatic tuning, see the related documents in the [algorithm description](../../algorithms_instruction/) directory. Currently, the following tuning algorithms are supported:
  - [Standing High algorithm](../../algorithms_instruction/standing_high.md): an automatic tuning algorithm based on the unquantization layer selection and outlier suppression policies.
