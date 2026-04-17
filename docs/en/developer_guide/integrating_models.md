# LLM Access Guide

## Overview
This document is intended for developers who need to connect their own models to msModelSlim. 
msModelSlim recognizes that quantization mechanisms and algorithms have their own application scopes and limitations. As new model structures are emerging, there is no one-size-fits-all model quantization method. 
To simplify the quantization process of self-owned models as much as possible, msModelSlim extracts the model conditions required for the quantization mechanism and algorithms to take effect, and describes them in the form of APIs. 
A model is described by a model adapter, which is a combination of API implementations. The quantization process of a self-owned model is streamlined by implementing the APIs of various mechanisms and algorithms.

## Concepts

### API

* An API is defined in the components of quantization mechanisms and algorithms, and describes the requirements of the corresponding components on models. For details about API definition and usage, see the documents and code of the corresponding components.
* The corresponding API needs to be implemented only when the corresponding component is used.
* APIs: [`msmodelslim/model/interface_hub.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/model/interface_hub.py)

### Model adapter

* A model adapter is a combination of component API implementations, and describes the features and behaviors of a model. These features and behaviors are used to serve the implementation of specific component APIs.
* A group of models with similar structures can share a model adapter, and a model adapter can be registered with multiple models.
* The `model_type` parameter in the `msmodelslim` command corresponds to the model name registered by the model adapter, which is used to match and create the model adapter.

## Model access

The following uses the model access in the [`Qwen3-32B`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/model/qwen3/model_adapter.py) W8A8 dynamic quantization scenario (scenario example for short) as an example.

###  1. Create a model adapter `py` file.

You are advised to save the file in the [`msmodelslim/model/`](https://gitcode.com/Ascend/msmodelslim/tree/master/msmodelslim/model) directory and name it `qwen3.py`.

### 2. Clarify the components involved in the quantization process and define the adapter class based on the combination of component APIs.

The model adapter class must be inherited from [`BaseModelAdapter`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/model/base.py).
   
According to experience, the accuracy drop of W8A8 dynamic quantization is small, and the outlier suppression algorithm is not required. In addition, rollback is seldom required. Therefore, in the scenario example, only quantization scheduling needs to be supported, and additional functions such as outlier quantization and sensitive layer analysis are not required. For details about how to access other algorithms, see [Appendix - Adaptation Guide for Available Algorithm Interfaces](#Adaptation Guide for Available Algorithm Interfaces).

```python
from typing import List, Any, Generator
from torch import nn
from msmodelslim.core.const import DeviceType
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.model.interface_hub import ModelSlimPipelineInterfaceV1
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.utils.logging import logger_setter


@logger_setter()
class Qwen3ModelAdapter(TransformersModel, # Inherits from BaseModelAdapter and simplifies the API implementation based on the general features and behaviors of the Transformers model.
                        ModelSlimPipelineInterfaceV1, # Mandatory, which is used for quantization scheduling.
                        ):
    pass
```

### 3. Implementing the Component Interface Methods

Implement the methods required by the API. The methods describe the model features and behaviors. If you use the IDE, you can quickly create API methods using the IDE and then fill in the function code.

```python
from msmodelslim.model.interface_hub import ModelSlimPipelineInterfaceV1
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func, \
    transformers_generated_forward_func
from msmodelslim.utils.logging import logger_setter


@logger_setter()
class Qwen3ModelAdapter(TransformersModel,
                        ModelSlimPipelineInterfaceV1
                        ):
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]: # describes how to convert the calibration dataset into batch inputs.
        return self._get_tokenized_data(dataset, device) # TransformersModel provides the default implementation based on the characteristics of the Transformers model.

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module: # Describes how to initialize the model.
        return self._load_model(device) # TransformersModel provides the default implementation based on the characteristics of the Transformers model.

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]: # describes how to segment the model, which must match the model structure.
        # The default implementation based on the DecoderLayer class is provided in msmodelslim/model/common/layer_wise_forward.py.
        yield from generated_decoder_layer_visit_func(model)

    def generate_model_forward(self, model: nn.Module, inputs: Any,
                               ) -> Generator[ProcessRequest, Any, None]: # Describes how to segment the forward process of the model. It must match the forward process of the model.
        # The default implementation of the forward process based on the DecoderLayer class is provided in msmodelslim/model/common/layer_wise_forward.py.
        yield from transformers_generated_forward_func(model,
                                                       inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None: # Describes whether to disable the KV cache, which can reduce the GPU memory usage.
        return self._enable_kv_cache(model, need_kv_cache) # The TransformersModel provides the default implementation based on the characteristics of the Transformers model.
```

### 4. Registering a Model

The model name is registered in the [`config.ini`](https://gitcode.com/Ascend/msmodelslim/blob/master/config/config.ini) configuration file so that models in the same series can use the same model adapter.

```ini
# In ModelAdapter, register the Qwen3-32B model in the qwen3 series. qwen3 corresponds to the Qwen3ModelAdapter model adapter.
[ModelAdapter]
default = default
deepseek_v3 = DeepSeek-V3, DeepSeek-V3-0324, DeepSeek-R1, DeepSeek-R1-0528, DeepSeek-V3.1
deepseek_v3_2 = DeepSeek-V3.2-Exp
qwen2_5 = Qwen2.5-7B-Instruct, Qwen2.5-32B-Instruct, Qwen2.5-72B-Instruct, Qwen2.5-Coder-7B-Instruct
qwen3 = Qwen3-8B, Qwen3-14B, Qwen3-32B # Add here.
qwen3_moe = Qwen3-30B, Qwen3-235B
qwq = Qwen-QwQ-32B, QwQ-32B
wan2_1 = Wan2_1, Wan2.1
qwen3_next = Qwen3-Next-80B-A3B-Instruct
wan2_2 = Wan2_2, Wan2.2

# If a new model adapter is added, you need to add it to ModelAdapterEntryPoints. Ensure that the key in ModelAdapter is the same as that in ModelAdapterEntryPoints. Otherwise, the configuration cannot take effect.
[ModelAdapterEntryPoints]
default = msmodelslim.model.default.model_adapter:DefaultModelAdapter
deepseek_v3 = msmodelslim.model.deepseek_v3.model_adapter:DeepSeekV3ModelAdapter
deepseek_v3_2 = msmodelslim.model.deepseek_v3_2.model_adapter:DeepSeekV32ModelAdapter
qwen2_5 = msmodelslim.model.qwen2_5.model_adapter:Qwen25ModelAdapter
qwen3 = msmodelslim.model.qwen3.model_adapter:Qwen3ModelAdapter
qwen3_moe = msmodelslim.model.qwen3_moe.model_adapter:Qwen3MoeModelAdapter
qwq = msmodelslim.model.qwq.model_adapter:QwqModelAdapter
wan2_1 = msmodelslim.model.wan2_1.model_adapter:Wan2Point1Adapter
qwen3_next = msmodelslim.model.qwen3_next.model_adapter:Qwen3NextModelAdapter
wan2_2 = msmodelslim.model.wan2_2.model_adapter:Wan2Point2Adapter
```
## Quantizing a Self-Owned Model

After the model adapter is compiled and registered, you can use the one-click quantization capability to quantize your own model.

### 1. Creating a YAML configuration file for W8A8 dynamic quantization

```yaml
apiversion: modelslim_v1
spec:
  process:
    - type: "linear_quant" # Linear layer quantization
      qconfig:
        act: # Activation quantization
          scope: "per_token" # Dynamic quantization
          dtype: "int8" # 8-bit integer quantization     
          symmetric: True # Symmetric quantization
          method: "minmax" # Use the minmax algorithm.
        weight: # Weight requantization
          scope: "per_channel" # Per-channel quantization
          dtype: "int8" # 8-bit integer quantization
          symmetric: True # Symmetric quantization     
          method: "minmax" # Use the minmax algorithm.    
      Include W8A8 dynamic quantization for the global : [ "*" ] # .
      exclude: [ "*down_proj*" ] # Roll back the down_proj layer.

  save:
    - type: "ascendv1_saver"
      part_file_size: 4 # The maximum size of each .safetensors weight file is 4 GB.
```

### 2. Quantizing a Self-Owned Model

You can run the following command to quantize your own model. If `trust_remote_code` is set to `True`, the code file in the floating-point model weight may be executed. Ensure that the floating-point model is from a secure and reliable source. In the preceding command, \${MODEL_PATH} indicates the path of the original floating-point weight, \${SAVE_PATH} indicates the user-defined path for saving the quantized weight, \${MODEL_TYPE} indicates the registered model name, and \${CONFIG_PATH} indicates the path of the YAML configuration file.

```bash
msmodelslim quant --model_path ${MODEL_PATH} \
                  --save_path ${SAVE_PATH} \
                  --device npu \
                  --model_type ${MODEL_TYPE} \
                  --config_path ${CONFIG_PATH} \
                  --trust_remote_code False
```

- For details about the usage and parameters, see `Quick Quantization Instructions` (../feature_guide/quick_quantization_v1/usage.md).

## Appendixes

### Adaptation Guide to Available Algorithm Interfaces {#Adaptation Guide to Available Algorithm Interfaces}

| Algorithm              | Algorithm Description      | Adaptation Guide      |
| ------------------ | ------------- | ------------- |
| SmoothQuant | [SmoothQuant: Outlier Suppression Algorithm Description](../quantization_algorithms/outlier_suppression_algorithms/smooth_quant.md)| [SmoothQuant adaptation](../quantization_algorithms/outlier_suppression_algorithms/smooth_quant.md#Model Adaptation)
| Iterative Smooth | [Iterative Smooth: Outlier Suppression Algorithm Description](../quantization_algorithms/outlier_suppression_algorithms/iterative_smooth.md)| [Iterative Smooth adaptation](../quantization_algorithms/outlier_suppression_algorithms/iterative_smooth.md#Model Adaptation)
| Flex Smooth Quant| [Flex Smooth Quant: Flexible Smooth Quantization Algorithm Description](../quantization_algorithms/outlier_suppression_algorithms/flex_smooth_quant.md)| [Flex Smooth Quant adaptation](../quantization_algorithms/outlier_suppression_algorithms/flex_smooth_quant.md#Model Adaptation)
| KV Smooth | [KVSmooth: Outlier Suppression Algorithm Description for KVCache Quantization](../quantization_algorithms/outlier_suppression_algorithms/kv_smooth.md)| [KV Smooth adaptation](../quantization_algorithms/outlier_suppression_algorithms/kv_smooth.md#Model Adaptation)
| QuaRot | [QuaRot: Description of the Rotation-based Outlier Suppression Algorithm](../quantization_algorithms/outlier_suppression_algorithms/quarot.md)| [QuaRot adaptation](../quantization_algorithms/outlier_suppression_algorithms/quarot.md#Model Adaptation)
| FA3 | [FA3 quantization: Description of the Flash Attention 3 Activation Quantization Algorithm](../quantization_algorithms/quantization_algorithms/fa3_quant.md)| [FA3 adaptation](../quantization_algorithms/quantization_algorithms/fa3_quant.md#Model Adaptation)
