# PDMIX: Description of the Activation Value Phase-wise Hybrid Quantization Algorithm

## Overview

- Problem: Traditional W8A8 static quantization uses static activation quantization parameters, which are prone to large quantization errors in long-context or distribution drift scenarios. To control the accuracy drop, a large number of layers need to be rolled back, which results in performance loss.
- Objective: The W8A8 dynamic and W8A8 static policies are used together in different phases. Only a small number of layers need to be rolled back to control the accuracy drop, and the performance gain similar to that of W8A8 static quantization can be obtained.
    - Prefilling phase: W8A8 dynamic quantization (per-token) is used to reduce the loss of quantization information in the input context and control the accuracy drop.
    - Decoding phase: W8A8 static quantization (per-tensor) is used to obtain the quantization performance gain and improve the inference performance.

> Note: The requantization modes in different phases must be the same. Otherwise, two quantized weights need to be stored. Therefore, the PDMIX quantization algorithm can be regarded as a `activation value quantization` algorithm, which is similar to W8.
> Per-channel weight requantization is combined.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../install_guide.md).

## Application Requirements

- Currently, only MindIE inference deployment is supported.
- If the accuracy drop of static quantization is large and a large number of layers need to be rolled back, you can replace the static quantization with PDMIX quantization.
- This algorithm is an activation value quantization algorithm in the linear layer quantization algorithm. The linear layer is implemented by torch.nn.Linear, which meets the algorithm requirements.

## Principles and Implementation

### Principle

- The weight requantization remains unchanged, and the activation value quantization uses the phase-wise adaptive hybrid quantization.
    - Prefilling: per-token dynamic quantization is used. The quantization parameters are calculated online at the token level to reduce the quantization error.
    - Decoding: per-tensor static quantization is used. The activation quantization parameters are calculated offline to reduce the quantization parameter calculation operations, reduce the inference latency, and improve the throughput.

### Implementation

The specific implementation is as follows:

- Quantization calibration: [`msmodelslim/core/quantizer/impl/minmax.py`](../../../msmodelslim/core/quantizer/impl/minmax.py)
  `ActPDMixMinmax`
- Quantization mode IR: [`msmodelslim/ir/w8a8_pdmix.py`](../../../msmodelslim/ir/w8a8_pdmix.py)
  `W8A8PDMixFakeQuantLinear`
- Related constant: `int8_pd_mix_asym` defined in `msmodelslim/ir/const.py `>](../../../ msmodelslim/ir/const.py)

## Function Description

### Ascend AI Processor Support
- Currently, only the Atlas A2 training and inference, and Atlas A3 training and inference series products support inference deployment.

### Usage Description

The PDMIX quantization algorithm is used through the YAML configuration file of ModelSlimV1.

```yaml
spec:
  process:
    - type: "linear_quant" # Quantization mode of the linear layer processor
      qconfig:
        act: # Activation value quantization configuration
          scope: "pd_mix" # prefilling: per_token; decoding: per_tensor
          dtype: "int8" # Currently, only INT8 is supported.
          symmetric: false # Asymmetric PDMIX quantization
          method: "minmax" # Currently, only the MinMax algorithm is supported.
        weight: # Weight requantization configuration  
          scope: "per_channel" # Currently, only per-channel weight quantization is supported.
          dtype: "int8" # Currently, only INT8 weight quantization is supported.
          symmetric: true # Only symmetric weight quantization is supported.
          method: "minmax" # Weight requantization algorithm
```

Currently, only MindIE supports the W8A8 PDMIX quantization mode. Therefore, only the `qconfig.weight.method` parameter can be adjusted. Other combinations of configurations are not implemented.
