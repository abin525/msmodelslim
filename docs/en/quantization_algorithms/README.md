---
toc_depth: 3
---
# Quantization Algorithm Overview

msModelSlim supports multiple advanced quantization algorithms, covering all aspects from outlier suppression to low-bit optimization. The following table summarizes the core algorithms supported and their main features by category.

## Outlier Suppression Algorithms
The outlier suppression algorithm aims to smooth the distribution of activation values and reduce the accuracy drop caused by quantization.

| Algorithm Name| Core Idea| Application Scenario| Description|
| :--- | :--- | :--- | :--- |
| **QuaRot** | Uses an orthogonal rotation matrix to smooth the distribution of activation values.| Suppresses activation outliers and improves accuracy.| [View details](outlier_suppression_algorithms/quarot.md)|
| **SmoothQuant** | Smooths activation and weight scaling together to smooth outliers.| Suppresses activation outliers.| [View details](outlier_suppression_algorithms/smooth_quant.md)|
| **Iterative Smooth** | Iteratively smooths and scales, and adjusts the distribution more precisely.| Accuracy optimization under complex distributions.| [View details](outlier_suppression_algorithms/iterative_smooth.md)|
| **Flex Smooth Quant** | Automatically searches for the optimal alpha/beta in two phases using grid search.| Flexibly adapts to different architectures.| [View details](outlier_suppression_algorithms/flex_smooth_quant.md)|
| **Flex AWQ SSZ** | Combines AWQ and SSZ to evaluate errors using real quantizers.| Automatically searches for the optimal smoothing parameters.| [View details](outlier_suppression_algorithms/flex_awq_ssz.md)|
| **KV Smooth** | Smooth suppression algorithm for KV cache.| Reduces the memory usage of the KV cache.| [View details](outlier_suppression_algorithms/kv_smooth.md)|

## Quantization algorithm
Includes weight requantization, activation quantization, and quantization solutions for specific structures.

| Algorithm Name| Type| Core Idea| Application Scenario| Description|
| :--- | :--- | :--- | :--- | :--- |
| **AutoRound** | Weight requantization optimization| Optimizes the rounding offset based on SignSGD to reduce the reconstruction error.| 4-bit ultra-low-bit quantization| [View details](quantization_algorithms/autoround.md)|
| **FA3 Quant** | Activation quantization| Per-head INT8 quantization for attention activation.| Long sequence and MLA architecture model| [View details](quantization_algorithms/fa3_quant.md)|
| **GPTQ** | Weight requantization optimization| Minimizes quantization errors through column-by-column optimization and error compensation.| High-precision weight requantization| [View details](quantization_algorithms/gptq.md)|
| **KVCache Quant** | KV cache quantization| Quantization solution for KV cache| Improves the inference efficiency of long sequences.| [View details](quantization_algorithms/kvcache_quant.md)|
| **Linear Quant** | Basic quantization| Performs weight requantization and activation quantization on the linear layer.| Basic quantization scenario| [View details](quantization_algorithms/linear_quant.md)|
| **PDMIX** | Hybrid phase quantization| Uses dynamic quantization for prefilling and static quantization for decoding.| Accelerates large model inference and balances accuracy and performance.| [View details](quantization_algorithms/pdmix.md)|
| **Histogram** | Activation quantization| Analyzes the histogram distribution and searches for the optimal clipping interval.| Filters outliers to improve accuracy.| [View details](quantization_algorithms/histogram_activation_quantization.md)|
| **MinMax** | Basic quantization| Determines the quantization range based on the maximum and minimum values.| Basic quantization scenario with low computational overhead| [View details](quantization_algorithms/minmax.md)|
| **SSZ** | Weight quantization.| Iteratively searches for the optimal scaling factor and offset.| Accuracy optimization for uneven weight distribution| [View details](quantization_algorithms/ssz.md)|
| **LAOS** | Low-bit quantization| Optimizes ultra-low-bit scenarios such as W4A4.| Ultimate compression requirements| [View details](quantization_algorithms/laos.md)|
| **Float Sparse** | Sparsification| Implements model floating-point sparsity based on the ADMM algorithm.| High compression ratio requirements| [View details](quantization_algorithms/float_sparse.md)|

## Auto tuning policy
Automatically searches for the optimal quantization configuration.

| Algorithm Name| Core Idea| Application Scenario| Description|
| :--- | :--- | :--- | :--- |
| **Standing High** | Accuracy protection policy for specific layers| Quantization loss mitigation for key layers| [View details](auto_tuning_strategies/standing_high.md)|

## Sensitive layer analysis
Evaluate the sensitivity of each layer of the model to quantization to help determine the accuracy protection policy.

| Algorithm Name| Core Idea| Application Scenario| Description|
| :--- | :--- | :--- | :--- |
| **std** | Evaluates the relationship between the data variation degree and the range based on the standard deviation.| The benchmark evaluation method is preferred in common quantization scenarios.| [View details](sensitive_layer_analysis/algorithms.md#1-std-standard-deviation--- standard deviation algorithm)|
| **quantile** | Evaluates the distribution robustness based on the quantile and interquartile range (IQR).| The data distribution has long tail effect or extreme outliers.| [View details](sensitive_layer_analysis/algorithms.md#2-quantile-quantile-based--- quantile algorithm)|
| **kurtosis** | Measures the sharpness and tail thickness of the distribution based on the kurtosis.| Scenarios where the impact of extreme values is identified and ultimate accuracy is pursued.| [View details](sensitive_layer_analysis/algorithms.md#3-kurtosis-kurtosis-based--- kurtosis algorithm)|


## Algorithm selection suggestions

- **For beginners**: You are advised to use **One-Click Quantization (V1)** first, which automatically integrates a proper combination of algorithms.
- **For ultimate accuracy**: You can use **QuaRot** and **AutoRound** together.
- **For long-sequence inference**: You are advised to enable **FA3 Quant** and **KVCache Quant**.
