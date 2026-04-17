## CalibratorAdapter

### Function
Quantization parameter configuration class for the MindSpeed-LLM model, which is inherited from Calibrator. The external APIs are the same as those of Calibrator. The CPU is not supported for quantization.

### Inheritance relationship
CalibratorAdapter is inherited from the Calibrator class and retains the same external APIs as Calibrator, including:
- run(): performs the quantization process.
- save(): saves the quantized model and weights.

### Prototype
```python
CalibratorAdapter(model, cfg: QuantConfig, calib_data=None, disable_level='L0', all_tensors=None, mix_cfg: Optional[dict] = None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model.| Mandatory.<br>Data type: PyTorch model.|
| cfg | Input| Configured QuantConfig class.| Mandatory.<br>Data type: QuantConfig.|
| calib_data | Input| Data for quantization calibration of LLMs. The input real data is used for label-free quantization.| Optional.<br>Data type: object.<br>The default value is **None**, indicating the data-free scenario. This parameter is required in the label-free scenario.<br>Input template: \[[input1],[input2],[input3]]].|
| disable_level | Input| Automatic rollback level. When the model accuracy drop is large, you can increase the level, but the number of rollback layers cannot be greater than the total number of model layers.| Optional.<br>Data type: string.<br>The following is a configuration example: (1) 'L0': default value, indicating that rollback is not performed. (2) 'L1': one layer is rolled back. (3) 'L2': two layers are rolled back. (3) 'L3': three layers are rolled back. (4) 'L4': four layers are rolled back. (5) 'L5': five layers are rolled back.<br>The rule applies.|
| all_tensors | Input| {name:tensor} used for layer-by-layer quantization calibration.| Optional.<br>Data type: dict.<br>Retain the default value **None**.|
| mix_cfg | Input| Mixed quantization configuration, which specifies the wildcard or layer name of **nn.Module** and the quantization type.<br>Key: **Wildcards are case-sensitive. In addition, the Python standard library fnmatch is used. Therefore, for details about the usage, see fnmatch.**| Optional.<br>Data type: dict.<br>The default value is **None**.<br>The following is a configuration example: {"\*down\*": "w8a16", "\*": "w8a8"}<br>**The quantization type (value in the dictionary) must be an internally identifiable configuration. Otherwise, an error will be reported.**<br>Currently, w8a8, w8a16 and w8a8_dynamic are supported.

### Example
Configure all parameters during QuantConfig initialization as required.
```python
from msmodelslim.pytorch.mindspeed_adapter import ModelAdapter, CalibratorAdapter
model = ModelAdapter(model)
quant_config = QuantConfig(dev_type='npu', pr=0.5, mm_tensor=False)
calibrator = CalibratorAdapter(model, quant_config, calib_data=dataset_calib, disable_level='L0')
calibrator.run() # Has the same usage as Calibrator.
calibrator.save(quant_weight_save_path) # Has the same usage as Calibrator.
```
