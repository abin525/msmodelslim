## quant_model()

### Function
In the quantization of a multimodal generation model, the unified quantization API needs to be called for quantization. This function is used to call the core quantization logic based on the quantization session configuration to complete quantization.

### Prototype
```python
quant_model(model: nn.Module, session_cfg: SessionConfig)
```

### Parameters
| Parameter| Input/Return| Description| Constraints|
| ------ | ---------- | ---- | -------- |
| model | Input| Part of the multimodal generation model to be quantized.| Mandatory.<br>Data type: nn.Module. Currently, only the transformer part of the multimodal generation model can be quantized. After the entire pipeline is loaded, select pipeline.transformer as the model.|
| session_cfg | Input| Quantization session configuration class, which is used to configure quantization-related parameters, calibration data, and operating devices.| Mandatory.<br>Data type: SessionConfig.|

### Example

```python
import torch
from ascend_utils.common.security.pytorch import safe_torch_load
from msmodelslim.quant.session.session import W8A8ProcessorConfig, W8A8QuantConfig, SaveProcessorConfig
from msmodelslim.quant.session.session import SessionConfig, quant_model

session_config = SessionConfig(
    processor_cfg_map={
        "w8a8": W8A8ProcessorConfig(
            cfg=W8A8QuantConfig(
                act_method='minmax'
            ),
            disable_names=[]
        ),
        "save": SaveProcessorConfig(
            output_path="./",
            safetensors_name=None,
            json_name=None,
            save_type=['safe_tensor'],
            part_file_size=None
        )
    },
    calib_data=safe_torch_load("calib_data.pth"),
    device="npu"
)

# Loading a pipeline.
pipeline = load_pipeline(...)

model = pipeline.transformer

quant_model(model, session_config)
```
