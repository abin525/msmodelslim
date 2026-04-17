## Calibrator

### Function
Quantization parameter configuration class, which encapsulates quantization algorithms by using the Calibrator class.

### Prototype
```python
Calibrator(cfg: QuantConfig, model, model_ckpt, calib_data=None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| cfg | Input| Configured QuantConfig class.| Mandatory.<br>Data type: QuantConfig.|
| model | Input| Model.|  Mandatory.<br>Data type: MindFormer model.|
| model_ckpt | Input| CKPT file of the model weights.|  Mandatory.<br>Data type: str.|
| calib_data | Input| Quantization calibration data of the LLM. The actual data is used for quantization.|  Optional.<br>Data type: object.<br>The default value is **None**.<br>Input template: \[[input1],[input2],[input3]]].|

### Example
```python
from msmodelslim.mindspore.llm_ptq import Calibrator, QuantConfig
quant_config = QuantConfig(disable_names=["lm_head"], fraction=0.01)
model = Model() # Load the model based on the actual situation.
calibrator = Calibrator(cfg=quant_config, model=model, model_ckpt="./model.ckpt", calib_data=dataset_calib)
```
