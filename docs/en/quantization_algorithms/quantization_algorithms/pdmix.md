# PDMIX: Description of the Activation Value Phase-wise Mixed Quantization Algorithm

## Overview

- Problem: Traditional W8A8 static quantization uses static activation quantization parameters, which are prone to large quantization errors in long-context or distribution drift scenarios. To control the accuracy drop, a large number of layers need to be rolled back, which results in performance loss.
- Objective: The W8A8 dynamic and W8A8 static strategies are used in the inter-phase mixed quantization algorithm. Only a small number of layers need to be rolled back to control the accuracy drop, and the performance gain similar to that of W8A8 static quantization can be obtained during output.
    - Prefilling phase: W8A8 dynamic quantization (per-token) is used to reduce the loss of quantization information in the input context and control the accuracy drop.
    - Decoding phase: W8A8 static quantization (per-tensor) is used to obtain the quantization performance gain during output and improve the inference performance.

> Note: The requantization modes in the inter-phase must be the same. Otherwise, two sets of quantized weights need to be stored. Therefore, the PDMIX quantization algorithm can be regarded as an `activation value quantization` algorithm, which is combined with W8 per-channel weight requantization.

## Preparations

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (see../../getting_started/install_guide.md).

## Application Requirements

- Currently, only MindIE inference deployment is supported.
- If the accuracy drop of static quantization is large and a large number of layers need to be rolled back, you can replace the algorithm with PDMIX quantization.
- This algorithm is an activation value quantization algorithm in the linear layer quantization algorithm. The linear layer is implemented by torch.nn.Linear, which meets the algorithm requirements.

## Principles and Implementation

### Principle

- The weight requantization mode remains unchanged, and activation value quantization uses the phase-wise adaptive mixed quantization.
    - Prefilling: per-token dynamic quantization. The quantization parameters are calculated online at the token level to reduce quantization errors.
    - Decoding: per-tensor static quantization. The activation quantization parameters are calculated offline to reduce the quantization parameter calculation operations, reduce the inference latency, and improve the throughput.

### Implementation

The specific implementation is as follows:

- Quantization calibration: `ActPDMixMinmax` in [`msmodelslim/core/quantizer/impl/minmax.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/core/quantizer/impl/minmax.py)
- Quantization mode IR: `W8A8PDMixFakeQuantLinear` in [`msmodelslim/ir/w8a8_pdmix.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/ir/w8a8_pdmix.py)
- Related constant: `int8_pd_mix_asym` defined in [`msmodelslim/ir/const.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/ir/const.py)

## Function Description

### Support by Ascend AI Processors
- Currently, only the inference deployment of Atlas A2 training and inference, and Atlas A3 training and inference series products is supported.

### Usage Description

The PDMIX quantization algorithm is used through the YAML configuration file of ModelSlimV1.

```yaml
spec:
  process:
    - type: "linear_quant" # Linear layer quantization mode processor
      qconfig:
        act: # Activation value quantization configuration
          scope: "pd_mix" # prefilling: per_token; decoding: per_tensor
          dtype: "int8" # Currently, only INT8 is supported.
          symmetric: false # Asymmetric for PDMIX quantization
          method: "minmax" # Currently, only the MinMax algorithm is supported.
        weight: # Weight requantization configuration  
          scope: "per_channel" # Currently, only per-channel weight quantization is supported.
          dtype: "int8" # Currently, only INT8 weight quantization is supported.
          symmetric: true # Only symmetric weight quantization is supported.
          method: "minmax" # Weight requantization algorithm.
```

Currently, only MindIE supports quantization, and only the W8A8 PDMIX mode is supported. Therefore, the only configurable parameter is `qconfig.weight.method`. Other combinations of configurations are not supported.
