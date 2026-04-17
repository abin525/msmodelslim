## process()

### Function
Uses the calibration dataset to perform the outlier suppression process, modifies the weights in the model, and improves the subsequent model quantization accuracy. No value is passed.

### Prototype
```python
process()
```

### Example
Initialize all parameters in AntiOutlierConfig as required.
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
