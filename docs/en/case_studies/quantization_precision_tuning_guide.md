# Quantization Accuracy Tuning Guide

## Overview

This document provides a systematic methodology for tuning quantization accuracy, following a progressive path: verifying the accuracy issue → adjusting the outlier suppression algorithm → adjusting the quantization strategy → adjusting the calibration dataset → performing unquantization.

**Key points:**

- **Preferentially use outlier suppression algorithms such as Iterative Smooth and Flex Smooth Quant to suppress activation outliers.**
- **Select a quantization method such as minmax, ssz, gptq, or autoround based on the scenario.**
- **Further improve the accuracy by optimizing the calibration dataset and rolling back sensitive layers.**

This document describes the operation methods, algorithm comparison, and configuration examples of each step, helping users efficiently quantize and deploy models with acceptable accuracy drop.

**Overview of the tuning path:**

Accuracy tuning is a systematic process that follows the following progressive path:

```text
Step 1: Verify the accuracy issue.
    ↓
Step 2: Adjust the outlier suppression algorithm (key step).
    ↓
Step 3: Adjust the quantization strategy.
    ↓
Step 4: Adjust the calibration dataset.
    ↓
Step 5: Perform unquantization (last resort).
```

**Core objectives:** 
Efficiently quantize and deploy models with acceptable accuracy drop.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../getting_started/install_guide.md).

## Detailed Tuning Steps

### Step 1: Verify the accuracy issue.

Before tuning, you must eliminate environmental interference and ensure that the problem is real.

| Verification Item   | Operation                       |
|--------|-----------------------------|
| Inference engine verification| Use the FP32 model to evaluate the target inference engine and check whether the original accuracy can be reproduced. |
| Evaluation result check| Check the evaluation output of the quantized model to ensure that there are no non-quantization issues such as context truncation or timeout.|
| Determine the fluctuation range.| Understand the accuracy fluctuation range of the evaluation dataset and determine whether the current accuracy drop is abnormal.|

### Step 2: Adjust the outlier suppression algorithm (key step).

**Core issue**: Outliers in activation values greatly expand the quantization range and occupy valid quantization bits, resulting in accuracy drop.

**Solution**: Use the outlier suppression algorithm to transfer the activation quantization difficulty to the weights.

#### Comparison of outlier suppression algorithms

| Algorithm| Algorithm Characteristics| Application Scenarios and Suggestions| Configuration Example Link|
|------|---------|---------------|-------------|
| Smooth Quant | Performs smoothing only on the norm-linear subgraph, and supports both symmetric and asymmetric quantization.| The accuracy of this algorithm is poor on popular models such as Qwen and DeepSeek. Therefore, this algorithm is not recommended.| [smooth_quant.md](../quantization_algorithms/outlier_suppression_algorithms/smooth_quant.md) |
| Iterative Smooth | The scale of layers such as o_proj and down_proj cannot be transferred because there is no adjacent LayerNorm. Symmetric/Asymmetric| **Preferentially used**. Fast running and high precision. It is preferentially used when the calibration dataset is an ultra-long sequence. Adjustable `alpha` parameter optimization| [iterative_smooth.md](../quantization_algorithms/outlier_suppression_algorithms/iterative_smooth.md) |
| Flex Smooth Quant | The optimal alpha and beta parameters are automatically searched for through two-phase grid search to achieve a more refined balance.| This method is used when the iterative smooth does not meet the requirements, the quantization time is insensitive, and the GPU memory is sufficient. Slow running speed| [flex_smooth_quant.md](../quantization_algorithms/outlier_suppression_algorithms/flex_smooth_quant.md) |
| Flex AWQ SSZ | Based on the ideas of AWQ and SSZ, the real quantizer is used to evaluate the MSE error and automatically search for the optimal alpha.| **Required for INT4 low-bit quantization**. The optimal parameters are searched for based on the quantization accuracy sensitivity of low-bit weights. Significant precision improvement, but slow running speed| [flex_awq_ssz.md](../quantization_algorithms/outlier_suppression_algorithms/flex_awq_ssz.md) |
| QuaRot | Outliers are rotated and transformed to weights and activations, and then distributed to multiple channels to smooth the distribution.| It can be used together with other algorithms as an alternative solution to further improve the precision. It is effective in extreme scenarios such as W4A4.| [quarot.md](../quantization_algorithms/outlier_suppression_algorithms/quarot.md) |
| KV Smooth | Specifically suppresses outliers in the key in the KV cache and migrates them to the query.| **Required for KV cache quantization**. The dynamic range of K is compressed without changing the attention score, improving the generation quality.| [kv_smooth.md](../quantization_algorithms/outlier_suppression_algorithms/kv_smooth.md) |
| LAOS | Collaborative optimization solution. Use Adapt Rotation (stage1/stage2) to optimize the rotation matrix and work with AutoRound to optimize weight rounding.| **W4A4 ultimate precision solution**. Currently, the Qwen3 dense series models are supported.| [laos.md](../quantization_algorithms/quantization_algorithms/laos.md) |

#### Summary and Suggestions

1. **Iterative Smooth**: It runs quickly and accurately, and is preferred in most scenarios.
2. **Symmetry selection**: In most cases, the asymmetric outlier suppression algorithm is better than the symmetric solution. However, you need to check whether the inference engine has adapted to the asymmetric outlier suppression algorithm in advance.
3. **Parameter optimization**: If the quantization accuracy of the Iterative Smooth Algorithm does not meet the expectation, you can adjust the `alpha` parameters for optimization.
4. **Advanced solution**: If the precision still cannot meet the requirements after the adjustment, you can enable the Flex Smooth Quant algorithm or use the QuaRot algorithm to implement collaborative optimization.

### Step 3: Select a quantization algorithm.

Select an appropriate algorithm based on the quantization object (weight/activation) and the number of bits. Quantization algorithm selection includes weight quantization method selection and activation quantization method selection.

#### Weight Quantization Method Comparison

| Quantization Method| Description| Quantization accuracy| Quantization speed| Application Scenarios and Suggestions|
|---------|------|-----|---|---------------|
| minmax | The minimum and maximum values of the weight tensor are used to determine the quantization range. The method is simple and the calculation speed is fast.| ★ | ★★★ | The INT8 quantization scenario is recommended. The method is simple, fast, and usually can obtain good precision.|
| ssz | The quantization error is minimized by iteratively searching for the optimal quantization parameter.| ★★ | ★★ | It is recommended in low-bit quantization scenarios such as INT4. Compared with `minmax`, more refined search can obtain higher quantization accuracy, but the speed is slow.|
| autoround | By introducing a learnable rounding offset parameter and adaptively adjusting the rounding direction of each weight with the SignSGD optimizer, the optimal rounding compensation is obtained through training.| ★★★ | ★ | If the precision of the `ssz` method does not meet the requirements, you can use the `autoround` method to further improve the precision, especially in the case of ultra-low bits.|
| gptq | The column-by-column quantization optimization mode minimizes the output error introduced by quantization and implements high-precision low-bit quantization.| ★★★ | ★ | If the accuracy of the `ssz` method does not meet the requirement, you can use the `gptq` method to further improve the accuracy.|

#### Configuration Example (YAML)

In the quantization configuration file, the weight requantization is usually configured in the `qconfig.weight` part of the `linear_quant` processor. For `autoround`, the dedicated `autoround_quant` processor is required.

```yaml
- type: "linear_quant" # Processor type: linear layer quantization
  qconfig:
    weight: # Weight requantization configuration
      scope: "per_channel" # Weight requantization granularity: per-channel quantization
      dtype: "int8" # Quantization data type. Default: int8.
      symmetric: true # Whether to perform symmetric quantization. Default: true.
      method: "minmax" # Quantization method. Default: minmax.
```

#### Summary and Suggestions

1. **INT8 weight requantization**: The `minmax` method is preferred, which ensures the highest speed while maintaining the accuracy.
2. **INT4 or lower-bit weight requantization**: The `ssz` method is preferred. If the accuracy is insufficient, try the `autoround` and `gptq` methods.
3. **Quantization granularity (`scope`)**: It is recommended that the per-channel (`per_channel`) granularity be used for weight requantization, which is finer than the per-tensor (`per_tensor`) granularity and can achieve higher quantization accuracy.
4. **Symmetry (`symmetric`)**: Weight quantization is usually set to `true` (symmetric quantization), which makes the computation simpler and more efficient.

#### Comparison of activation quantization methods

| Quantization Method| Description| Quantization accuracy| Quantization speed| Application Scenarios and Suggestions|
|---------|------|-----|-----|---------------|
| minmax | The minimum and maximum values of the activation tensor are collected to determine the quantization range. The method is simple and the calculation speed is fast.| ★ | ★★ | **General**. Applicable to most model quantization scenarios|
| histogram | By analyzing the histogram distribution, search for the optimal truncation interval to filter and activate outliers.| ★★ | ★  | When the activation distribution has a long tail and the minmax effect is poor, try this method to improve the W8A8 precision.|
| fa3_quant | Per-head INT8 quantization for Q/K/V in the MLA architecture| ★★ | ★★ | **Dedicated for DeepSeek-V3/R1 series**. A dedicated `fa3_quant` processor is required to adapt to the distribution differences of different attention heads.|

#### Activation value quantization granularity selection

Activation value quantization supports multiple granularities, which directly affects the precision and performance.

| Granularity Type| Description| Applicable Scenario|
|---------|------|---------|
| per_tensor | The entire tensor uses a set of quantization parameters. Static quantization. The computing is simple and the performance is the best. Almost all hardware supports this function. However, when the data distribution difference in the tensor is large, the quantization error is significant.| Used for optimal performance|
| per_token | Each token uses an independent set of quantization parameters. Dynamic quantization. The quantization granularity is finer, and higher quantization accuracy can be obtained. However, the calculation is more complex and the performance is poor.| Used for higher precision|
| pd_mix | In the prefill phase, `per_token` is used. In the decode phase, `per_tensor` is used. Hybrid policy. Aims to balance precision and performance.| It is used when the precision and performance need to be balanced to improve the W8A8 precision.|

#### Configuration Example (YAML)

In the quantization configuration file, activation value quantization is usually configured in the `qconfig.act` part of the `linear_quant` processor.

```yaml
- type: "linear_quant" # Processor type: linear layer quantization
  qconfig:
    act: # Activation value quantization configuration
      scope: "per_tensor" # Static quantization flag: The entire tensor shares the same quantization parameters.
      dtype: "int8" # Quantization data type. Default: int8.
      symmetric: false # Whether to perform symmetric quantization. Default: false.
      method: "minmax" # Quantization method. Default: minmax.
    weight: # Weight requantization configuration.
      scope: "per_channel" # Weight requantization granularity: per-channel quantization.
      dtype: "int8" # Quantization data type. Default: int8.
      symmetric: true # Whether to perform symmetric quantization. Default: true.
      method: "minmax" # Quantization method. Default: minmax.
```

#### Summary and Suggestions

1. **Quantization method**: The `minmax` method is preferred. If the accuracy is insufficient, you can use the `histogram` method.
2. **Quantization granularity (`scope`)**:
   - `per_tensor` (static quantization) is used when higher performance is required.
   - `per_token` (dynamic quantization) is used when higher accuracy is required.
   - `pd_mix` (hybrid strategy) is used when both accuracy and performance need to be balanced.
3. **Symmetric (`symmetric`)**: Activation quantization is usually set to `false` (asymmetric quantization) to better adapt to the data distribution with a non-zero center.

### Step 4: Adjust the calibration dataset.

When the algorithm tuning effect is limited, you can optimize the calibration dataset to improve the accuracy of the quantized model. The quality of the calibration dataset directly affects the accuracy of the quantization parameters.

#### Calibration dataset optimization policies

| Adjustment Policy| Operation| Optimization Purpose|
|---------|---------|---------|
| Increasing the data volume| Increase the data volume properly (recommended: 10 to 50 samples).| Improve the accuracy of quantization parameter estimation.|
| Matching the application scenario| Use data that matches the model application scenario (for example, use Chinese data for Chinese models and code data for code models).| Make the calibration data more similar to the actual application scenario.|
| Balancing data distribution| Extract samples from multiple datasets and mix them to balance data distribution.| Improve the diversity and balance of data distribution.|
| Delete abnormal data.| Delete calibration data that causes a significant decrease in accuracy.| Reduce the interference of abnormal samples on quantization parameters.|
| Add badcase.| Add badcase data of the model on the dataset to better reflect the actual input distribution of the model.| Help the quantized model learn difficult samples and improve accuracy.|

#### Summary and Suggestions

1. **Data volume**: You are advised to use 10 to 50 samples. Too few samples may fail to estimate quantization parameters, while too many samples may increase the quantization time.
2. **Scenario matching**: Preferentially use data that matches the model application scenario to ensure that the calibration dataset can represent the actual application scenario.
3. **Data quality**: Delete abnormal data in a timely manner to avoid negative impact on quantization parameters.
4. **Difficult samples**: Properly adding badcase data helps improve the quantization accuracy of the model on difficult samples.

### Step 5: Quantization rollback (final method)

If the accuracy requirement cannot be met even after the algorithm and calibration dataset are adjusted, roll back the most sensitive layers in the model to maintain high accuracy (FP16/BF16) and recover the accuracy drop caused by quantization.

**Application Scenario**

- The accuracy requirement cannot be met after steps 1 to 4 are performed.
- A more refined balance needs to be struck between accuracy and performance.
- Some specific layers are extremely sensitive to quantization and need to maintain high accuracy.

#### Operation Process

##### Step 1: Analyze sensitive layers.

Use the sensitive layer analysis tool provided by msModelSlim to identify quantization-sensitive layers. For details, see the [Quantization-Sensitive Layer Analysis User Guide](../feature_guide/sensitive_layer_analysis/analyze_api_usage.md).

**Function description**

- **Automatic evaluation**: The tool automatically evaluates the sensitivity of linear layers in the model to quantization operations and generates a quantization sensitivity score for each analyzable object.
- **Decision-making basis**: You can determine which highly sensitive layers need to be rolled back based on the generated sensitivity scores.

##### Step 2: Configure rollback.

Based on the analysis result in step 1, use the `exclude` field in the YAML configuration file of the quantization strategy to exclude the highly sensitive layers that need to be rolled back.

#### Configuration Example

```yaml
apiversion: modelslim_v1 # Protocol version

spec:
  process: # Processor list
    - type: "linear_quant" # Processor type: linear layer quantization
      qconfig:
        act: # Activation quantization configuration.
          scope: "per_tensor" # Static quantization flag: The entire tensor shares the same quantization parameters.
          dtype: "int8" # Quantization data type. Default: int8.
          symmetric: false # Whether to perform symmetric quantization. Default: false.
          method: "minmax" # Quantization method. Default: minmax.
        weight: # Weight requantization configuration.
          scope: "per_channel" # Quantization granularity. Channel-wise quantization.
          dtype: "int8" # Quantization data type. Default: int8.
          symmetric: true # Whether to perform symmetric quantization. Default: true.
          method: "minmax" # Quantization method. Default: minmax.
      include : ["*"] # Layers to be included, supporting wildcard characters. Default: ["*"].
      Layers to be excluded from exclude: ["*model.layers.*.mlp.down_proj*"] #. Default: []. All mlp.down_proj layers are rolled back here.
```

#### Summary and Suggestions

1. **Preferred rollback object**: According to experience, the `mlp.down_proj` layer is usually one of the most quantization-sensitive layers and should be rolled back first.
2. **Costs**: Rolling back quantization will partially reduce the performance improvement and memory saving benefits brought by quantization. The number and scope of layers to be rolled back should be determined based on specific service objectives.
3. **Rollback strategy**: It is recommended that you start from the most sensitive layer and gradually roll back the layers to find the optimal balance between accuracy and performance.
