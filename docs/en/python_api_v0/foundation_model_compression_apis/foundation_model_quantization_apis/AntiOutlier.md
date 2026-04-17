## AntiOutlier

### Function
Builds a class for abnormal values and transfers the model, config for abnormal value suppression, and calibration data.

### Prototype
```python
AntiOutlier(model, calib_data=None, cfg=None, norm_class_name = None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model used for outlier suppression.| Mandatory.<br>Data type: PyTorch model.|
| calib_data | Input| Calibration data for outlier suppression.| Optional.<br>Data type: object.<br>The default value is **None**.<br>Input template: \[[input1],[input2],[input3]]].|
| cfg | Input| Configured AntiOutlierConfig class.| Optional.<br>Data type: Config.|
| norm_class_name | Input| Name of the user-defined norm class| Optional.<br>Data type: str.<br>The default value is None. If the system fails to automatically identify the norm, you need to manually enter the user-defined name of the norm class, for example, norm_class_name = 'LlamaRMSNorm'.|

### Example
Set all parameters during AntiOutlier initialization as required.
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlier, AntiOutlierConfig
anti_config = AntiOutlierConfig(anti_method="m2")
anti_outlier = AntiOutlier(model, calib_data=dataset_calib, cfg=anti_config)
anti_outlier.process() 
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0') 
calibrator.run(int_infer=False) 
calibrator.save(quant_weight_save_path)
```
