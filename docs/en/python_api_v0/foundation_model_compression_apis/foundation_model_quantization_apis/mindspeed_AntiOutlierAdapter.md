## AntiOutlierAdapter

### Function
Constructs a class for outlier suppression and transfers the model, outlier suppression configuration, and calibration data. The input API is the same as that of AntiOutlier in llm_ptq. The CPU is not supported.

### Prototype
```python
AntiOutlierAdapter(model, calib_data=None, cfg=None, norm_class_name = None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model used for outlier suppression.| Mandatory.<br>Data type: PyTorch model.|
| calib_data | Input| Calibration data for outlier suppression.| Optional.<br>Data type: object.<br>The default value is **None**.<br>Input template: \[[input1],[input2],[input3]]].|
| cfg | Input| Configured AntiOutlierConfig class.| Optional.<br>Data type: Config.|
| norm_class_name | Input| Name of the user-defined norm class| Optional.<br>Data type: str.<br>The default value is None. If the system fails to automatically identify the norm, you need to manually enter the user-defined norm class name, for example, norm_class_name = 'LlamaRMSNorm'.|

### Example
Configure all parameters during QuantConfig initialization as required.
```python
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlierConfig
from msmodelslim.pytorch.mindspeed_adapter import ModelAdapter, AntiOutlierAdapter, CalibratorAdapter
model = ModelAdapter(model)
anti_config = AntiOutlierConfig(anti_method="m5", dev_type='npu')
anti_outlier = AntiOutlierAdapter(model, calib_data=dataset_calib, cfg=anti_config)
anti_outlier.process() 
calibrator = CalibratorAdapter(model, quant_config, calib_data=dataset_calib, disable_level='L0') 
calibrator.run(int_infer=False) 
calibrator.save(quant_weight_save_path)
```
