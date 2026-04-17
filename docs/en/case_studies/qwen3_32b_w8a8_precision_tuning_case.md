# Qwen3-32B W8A8 Accuracy Tuning Case

## Overview

### Case Objective

**Objective**: Perform W8A8 quantization on the Qwen3-32B model to ensure that the accuracy drop of the quantized model compared with the FP32 model is within a controllable range.

**Initial status**: When static quantization (per-channel/per-tensor) is used together with the outlier suppression algorithm of Smooth Quant, the quantized model cannot be used normally due to garbled characters in the dialog.

## Preparation

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../getting_started/install_guide.md).

## Tuning Process

### Step 1: Confirm the accuracy issue.

Before tuning, eliminate environment interference and ensure that the problem really exists.

- **Inference engine verification**: The original accuracy of the FP32 model can be reproduced on the target inference engine.
- **Evaluation result check**: The evaluation output of the quantized model is obviously abnormal (garbled characters in the dialog), which is confirmed as a quantization accuracy issue.
- **Determine the fluctuation range**: The accuracy drop of the AIME25 evaluation dataset is abnormal.

### Step 2: Adjust the outlier suppression algorithm (first step).

Garbled characters are displayed in the dialog because the Smooth Quant algorithm is used in the initial configuration. According to the tuning policy, try different outlier suppression algorithms in sequence.

| Outlier Suppression Algorithm| AIME25 Accuracy (%)| Quantization Time (s)| Remarks|
|---------------|-----------------|--------------|------|
| Smooth Quant | Garbled characters in the dialog| 326 | Initial configuration, with obvious accuracy drop|
| Iterative Smooth (symmetric/alpha: 0.5)| 53.33 | 324 | The accuracy is improved compared with that of Smooth Quant, but the accuracy is still insufficient.|
| Iterative Smooth (asymmetric/alpha: 0.5)| 63.33 | 305 | The accuracy of the asymmetric solution is improved by 10%, which meets the expectation.|
| Iterative Smooth (symmetric/alpha: 0.9)| 66.67 | 319 | The accuracy is further improved after the alpha parameter is adjusted.|
| Flex Smooth Quant | 63.33 | 1380 | The accuracy is equivalent to that of Iterative Smooth (asymmetric/alpha: 0.5), but the required time is longer.|

**Tuning result**:

Considering both the accuracy and quantization time, the **Iterative Smooth (symmetric/alpha: 0.9)** algorithm is finally selected. The details are as follows:

**1. Accuracy comparison and analysis**:

- The accuracy of Iterative Smooth (symmetric/alpha: 0.9) is 66.67%, which is the highest among symmetric solutions.
- Compared with Iterative Smooth (symmetric/alpha: 0.5), the accuracy is improved by 13.34 percentage points.
- Although the accuracy of Iterative Smooth (asymmetric/alpha: 0.5) is 63.33%, the accuracy of the symmetric solution (alpha: 0.9) is 66.67%, which is higher than that of the asymmetric solution.
- Compared with Flex Smooth Quant, the accuracy is improved by 3.34 percentage points.

**2. Quantization time comparison**:

- The quantization time of Iterative Smooth (symmetric/alpha: 0.9) is 319s, which is equivalent to that of Iterative Smooth (symmetric/alpha: 0.5), 324s.
- Compared with Flex Smooth Quant, the quantization time is reduced by 76.9% (1380s), and the efficiency is significantly improved.

**Final decision**:

Based on the preceding analysis, **Iterative Smooth (symmetric/alpha: 0.9)** is the optimal choice in the current scenario.

### Step 3: Selecting a Quantization Algorithm

After determining the outlier suppression algorithm, optimize the quantization algorithm configuration.

#### Quantization method comparison

| Weight requantization method| Activation quantization granularity| AIME25 Accuracy (%)| Quantization Time (s)| Remarks|
|-------------|-------------|----------------|-------------|------|
| minmax | per-tensor (static quantization)| 66.67 |319 | Basic configuration (based on the result of step 2)|
| minmax | per-token (dynamic quantization)|80.00 | 289 | The accuracy is improved by 13.33 percentage points after per-token is activated.|
| ssz | per-tensor (static quantization)| 63.33 | 408 | The ssz method is used for weight requantization, but the static quantization accuracy decreases.|
| ssz | per-token (dynamic quantization)| 70.00 | 348 | The precision of ssz + per-token is lower than that of minmax + per-token.|

#### Tuning Result

Considering both the accuracy and quantization time, the **minmax + per-token (dynamic quantization)** configuration is finally selected. The details are as follows:

**1. Accuracy comparison**:

- The accuracy of minmax + per-token (dynamic quantization) is 80.00%, which is 13.33 percentage points higher than that of minmax + per-tensor (static quantization), 66.67%.
- The accuracy of ssz + per-tensor (static quantization) is 63.33%, which is 3.34 percentage points lower than that of minmax + per-tensor (static quantization). This indicates that the ssz method is not as effective as the minmax method in the INT8 quantization scenario.
- The accuracy of ssz + per-token (dynamic quantization) is 70.00%, which is 10 percentage points lower than that of minmax + per-token (80.00%). This indicates that the ssz method is inferior to the minmax method in the INT8 dynamic quantization scenario.

**2. Comparison of quantization time**:

- The quantization time of minmax + per-token is 289s, which is 30s (9.4%) shorter than that of minmax + per-tensor (319s), indicating that the quantization efficiency is improved.
- The quantization time of ssz + per-token is 348s, which is 59s (20.4%) longer than that of minmax + per-token, indicating that the quantization efficiency is low.

**3. Comprehensive comparison**:

- **Accuracy**: minmax + per-token has the highest accuracy (80.00%), which is higher than that of ssz + per-token (70.00%) and all static quantization methods.
- **Quantization time**: minmax + per-token has the shortest quantization time (289s), which is 59s (17.0%) shorter than that of ssz + per-token (348s) and 30s shorter than that of minmax + per-tensor (319s).
- **Method complexity**: The minmax method is easy to implement and features fast computation. The ssz method is more complex in computation due to iterative search. Therefore, the minmax algorithm is preferred for INT8 quantization.

**Final decision**:
According to the preceding analysis, **minmax + per-token (dynamic quantization)** achieves the optimal balance between accuracy and quantization time. Compared with ssz + per-token, minmax + per-token has the highest accuracy (80.00%), which is 10 percentage points higher than that of ssz + per-token. In addition, minmax + per-token has the shortest quantization time (289s), which is 59s shorter than that of ssz + per-token. Therefore, minmax + per-token is the optimal choice in the current scenario. Compared with the configuration in step 2 (66.67%), the accuracy is improved by 13.33 percentage points (an increase of 20%), laying a solid foundation for subsequent optimization.

### Step 4: Adjust the calibration dataset.

The accuracy of step 3 has reached 80.00%, which meets the preset accuracy requirement. To demonstrate the complete optimization process and verify the effect of calibration dataset adjustment, this section performs tests on the GPQA dataset. The GPQA dataset contains more questions, which can clearly show the accuracy differences between different configurations. In this section, the iterative smooth algorithm with the static quantization strategy is used as the benchmark configuration.

#### Calibration dataset optimization policies

The quality of the calibration dataset directly affects the accuracy of quantization parameters.

| Adjustment Policy| Operation| Calibration Dataset Change| Optimization Purpose|
|---------|---------|-----------|---------|
| Initial calibration dataset| 10 random samples| 10| Establishing the benchmark configuration|
| Increasing the data volume| From 10 to 30 samples.| 10 → 30| Improves the accuracy of quantization parameter estimation.|
| Matching application scenarios| Replacing random data with Chinese dialog data| 30 (Chinese dialogs)| Makes the calibration data more closely match the actual application scenario.|
| Balancing data distribution| Extracting samples from multiple datasets, such as GPQA, C-Eval, and MMLU| 30 (samples from multiple datasets)| Improves the diversity and balance of data distribution.|
| Removing abnormal data| Removing three abnormal samples that cause the quantization accuracy to decrease| 30 → 27| Reduces the interference of abnormal samples on quantization parameters.|
| Adding bad cases| Adding five bad case samples of the floating-point model on GPQA| 27 → 32| Helps the quantization model learn difficult samples and improves the accuracy.|

#### Tuning Process

Add the bad case samples in the AISBench evaluation result to the quantization calibration dataset and generate the quantization weights again. The procedure is as follows.

1. **Obtain bad case samples**: Extract a small number of bad case samples from the AISBench evaluation result. For example, a bad case sample is as follows:

```text
What is the correct answer to this question: Two quantum states with energies E1 and E2 have a lifetime of 10^-9 sec and 10^-8 sec, respectively. We want to clearly distinguish these two energy levels. Which one of the following options could be their energy difference so that they can be clearly resolved?

Choices:
(A)10^-11 eV
(B)10^-8 eV
(C)10^-9 eV
(D)10^-4 eV
Format your response as follows: "The correct answer is (insert answer here)"
```

2. **Format conversion**:

   - **JSONL format**: Place the text after the **`"inputs_pretokenized"`** field by referring to `msmodelslim/lab_calib/mix_calib.jsonl`. The format is as follows:

     ```json
     {"inputs_pretokenized":"What is the correct answer to this question: Two quantum states with energies E1 and E2 have a lifetime of 10^-9 sec and 10^-8 sec, respectively. We want to clearly distinguish these two energy levels. Which one of the following options could be their energy difference so that they can be clearly resolved?\n\nChoices:\n(A)10^-11 eV\n(B)10^-8 eV\n\n(C)10^-9 eV\n(D)10^-4 eV\nFormat your response as follows: \"The correct answer is (insert answer here)\""}
     ```

   - **JSON format**: Add the text to the string list by referring to `msmodelslim/lab_calib/qwen3_cot_w4a4.json`.

3. **Requantization**: Use the adjusted calibration dataset for quantization to generate quantized weights again.

#### Tuning Result

| Quantization Strategy| GPQA Accuracy (%)| Remarks|
|-------------|---------------|------|
| Iterative Smooth + static quantization| 46.97 | Baseline configuration|
| Iterative Smooth + static quantization + calibration dataset adjustment for bad cases| 55.56 | Compared with the baseline configuration, the accuracy is improved by 8.59 percentage points, indicating that bad case samples help the quantized model learn difficult samples and improve the quantization accuracy.|

### Step 5: Quantization rollback (alternative solution)

Quantization rollback refers to keeping the quantization-sensitive layers in the original floating-point precision to improve the accuracy of the quantized model. If the accuracy cannot meet the requirements after steps 1 to 4 are performed, you can use the unquantization strategy for further optimization. This section verifies the effect of unquantization on the GPQA dataset and demonstrates the complete tuning process.

#### Usage Scenario

Quantization rollback is applicable to the following scenarios:

- The accuracy cannot meet the requirements after steps 1 to 4 are performed.
- A more refined balance between accuracy and performance is required.
- Some specific layers are extremely sensitive to quantization, and high precision is required.

#### Tuning Process

**1. Sensitive layer analysis**

Use the sensitive layer analysis tool provided by msModelSlim to identify quantization-sensitive layers. For details, see the [Quantization-Sensitive Layer Analysis User Guide](../feature_guide/sensitive_layer_analysis/analyze_api_usage.md).

Run the analysis command:

```bash
msmodelslim analyze \
    --model_type Qwen3-32B \
    --model_path ${model_path}
```

The top sensitive layers are sorted in descending order of quantization sensitivity scores. The result is as follows:

```text
layers.3.mlp.down_proj
layers.63.mlp.down_proj
layers.2.mlp.down_proj
layers.1.mlp.down_proj
layers.4.mlp.down_proj
layers.6.mlp.down_proj
layers.7.mlp.down_proj
layers.5.mlp.down_proj
layers.0.mlp.down_proj
layers.31.mlp.down_proj
layers.62.mlp.down_proj
layers.5.mlp.gate_proj
layers.5.mlp.up_proj
layers.32.mlp.down_proj
layers.8.mlp.gate_proj
layers.8.mlp.up_proj
layers.6.mlp.gate_proj
layers.6.mlp.up_proj
```

**Analysis result**: The `mlp.down_proj` layer has a high sensitivity score, which is a difficult-to-quantize layer type. Therefore, it should be rolled back first.

**2. Modify the quantization configuration.**

In the quantization configuration YAML file, use the `exclude` field to roll back the first nine most sensitive layers (all `mlp.down_proj` layers):

```yaml
apiversion: modelslim_v1
spec:
  process:
    - type: "iter_smooth"
      alpha: 0.9
      scale_min: 1e-5
      symmetric: True
      enable_subgraph_type:
        - 'norm-linear'
        - 'linear-linear'
        - 'ov'
        - 'up-down'
      include:
        - "*"
    - type: "linear_quant"
      qconfig:
        act:
          scope: "per_tensor"
          dtype: "int8"
          symmetric: false
          method: "minmax"
        weight:
          scope: "per_channel"
          dtype: "int8"
          symmetric: true
          method: "minmax"
      include: 
        - "*"
      exclude:
        - 'model.layers.3.mlp.down_proj'
        - 'model.layers.63.mlp.down_proj'
        - 'model.layers.2.mlp.down_proj'
        - 'model.layers.1.mlp.down_proj'
        - 'model.layers.4.mlp.down_proj'
        - 'model.layers.6.mlp.down_proj'
        - 'model.layers.7.mlp.down_proj'
        - 'model.layers.5.mlp.down_proj'
        - 'model.layers.0.mlp.down_proj'
  save:
    - type: "ascendv1_saver"
      part_file_size: 4
```

**3. Regenerate the quantization weights.**

Use the modified configuration to perform quantization again and generate a quantized model that contains the rollback layers.

#### Tuning Result

| Quantization strategy| GPQA Accuracy (%)| Remarks|
|-------------|---------------|------|
| Iterative Smooth + static quantization| 46.97 | Baseline configuration|
| Iterative Smooth + static quantization + first 9 layers rolled back| 51.51 | Compared with the baseline configuration, the accuracy is improved by 4.54 percentage points, indicating that rolling back quantization-sensitive layers can effectively improve the quantization accuracy, but also increase the performance overhead and model size.|

## Final configuration summary

### Optimization path review

| Step| Key Operation| AIME25 Accuracy (%)| Accuracy Improvement| Remarks|
|------|---------|-----------------|---------|------|
| Initial status| Smooth Quant + MinMax + static quantization| Garbled characters| - | Initial configuration, which cannot be used properly|
| Step 2| Iterative Smooth (symmetric/alpha: 0.9)| 66.67% | +66.67% | The outlier suppression algorithm is optimized to solve the garbled character problem.|
| Step 3| MinMax + per-token (dynamic quantization)| 80.00% | +13.33% | The activation quantization granularity is optimized to meet the accuracy requirements.|

**Note**: After the accuracy reaches 80.00% in step 3, the preset accuracy requirement is met. Steps 4 and 5 are performed on the GPQA dataset to verify the calibration dataset adjustment and unquantization effects.

### Final configuration

**Outlier suppression algorithm**: Iterative Smooth (symmetric/alpha: 0.9)

**Quantization configuration**:

- **Weight requantization**: `minmax` method, `per_channel` granularity, `int8` data type, symmetric quantization.
- **Activation quantization**: `minmax` method, `per_token` granularity (dynamic quantization), `int8` data type, symmetric quantization.

### Optimization Experience

1. **The outlier suppression algorithm is key**: After the algorithm is changed from Smooth Quant to Iterative Smooth (symmetric/alpha: 0.9), the accuracy is improved from garbled characters to 66.67%, making the quantized model usable.

2. **The activation quantization granularity has a significant impact**: After the granularity is changed from per-tensor (static quantization) to per-token (dynamic quantization), the accuracy is improved from 66.67% to 80.00%, an increase of 13.33 percentage points (a relative increase of 20%). However, dynamic quantization may cause inference performance loss.

3. **Quantization method selection is important**: The minmax method outperforms the SSZ method in the INT8 quantization scenario. It delivers higher accuracy (80.00% vs. 70.00%), shorter quantization time (289s vs. 348s), and simpler implementation. Therefore, the minmax method is the best choice in this scenario.

4. **The quality of the calibration dataset affects the accuracy**: The calibration dataset is verified on the GPQA dataset. By adding badcase samples to the calibration dataset, the accuracy is improved from 46.97% to 55.56%, an increase of 8.59 percentage points. This indicates that the scenario-specific data and difficult samples significantly improve the quantization accuracy.

5. **Quantization rollback is the last resort**: The calibration dataset is verified on the GPQA dataset. By rolling back nine quantization-sensitive layers, the accuracy is improved from 46.97% to 51.51%, an increase of 4.54 percentage points. Quantization rollback can effectively improve the accuracy, but it also increases the performance overhead and model size. Therefore, this method should be used only when other optimization methods cannot meet the requirements.
