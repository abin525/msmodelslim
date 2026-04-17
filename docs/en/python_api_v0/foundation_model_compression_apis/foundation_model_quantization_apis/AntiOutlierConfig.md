## AntiOutlierConfig

### Function
Builds a config to suppress abnormal values.

### Prototype
```python
AntiOutlierConfig(w_bit=8, a_bit=8, anti_method="m2", dev_type="cpu", dev_id=None, w_sym=True)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| w_bit | Input| Weight quantization bit.| Optional.<br>Data type: int.<br>The default value is 8, which cannot be changed.|
| a_bit | Input| Quantization bit of the activation layer.| Optional.<br>Data type: int.<br>Default value: **8**.<br>When anti_method is set to m3, the value can be changed to 16.|
| anti_method | Input| anti_outlier usage for suppressing abnormal values.| Optional.<br>Data type: string.<br>The default value is m2. The value can be m1, m2, m3, m4, m5, or m6.<br>(1) m1: outlier suppression mode 1.<br>(2) m2: outlier suppression mode 2, which is recommended.<br>(3) m3: AWQ algorithm.<br>(4) m4: smooth optimization algorithm.<br>(5) m5: CBQ quantization algorithm.<br>(6) m6: Flex smooth quantization algorithm.<br>Note: The m4 mode does not support quantization of the telechat model. In m3 mode, the expert structure is not processed when the MOE model is processed. The m2 mode does not support the w8a8-pertoken scenario of the MOE model. Currently, the qwen-vl and llava-v1.5-7b multi-modal models have been adapted.|
| disable_anti_names | Input| Specifies that outlier suppression is not performed on some layers.| Optional.<br>Data type: list<br>The default value is [].<br>This parameter takes effect only when anti_method is set to m6. Only the o layer can be passed.|
| flex_config | Input| Configuration file in m6 mode.| Optional.<br>Data type: dict.<br>This parameter takes effect only when anti_method is set to m6. It contains two configuration items: alpha and beta, both of which are of the float type. The value range is [0, 1]. The default value is None. It is used to control the smoothness of the algorithm. If both alpha and beta are specified as specific values, these values are directly used. If either value is not specified (that is, the value is None), the algorithm automatically performs optimization to calculate the optimal alpha and beta values for outlier suppression.|
| dev_type | Input| Device type.| Optional.<br>Data type: string.<br>The value can be ['cpu', 'npu']. The default value is 'cpu'.|
| dev_id | Input| Device ID.| Optional.<br>Data type: int.<br>Default value: **None**.<br>This parameter is valid only when dev_type is set to npu. The device ID specified by dev_id has a higher priority than the device ID specified by the environment variable.|
| w_sym | Input| Whether to symmetrically quantize the weight.| Optional.<br>Data type: bool<br>Default value: **True**.<br>When anti_method is set to m3, the value can be False, which must be the same as that of the w_sym parameter in QuantConfig.|

### Example
Configure all parameters during QuantConfig initialization as required.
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

The following is an example when anti_method is set to m6:
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlier, AntiOutlierConfig
# Specifies that the o layer does not suppress abnormal values.
keys = ['.o_proj']
disable_names = []
for name, mod in model.named_modules():
    if isinstance(mod, torch.nn.Linear):
        for key in keys:
            if key in name:
                disable_names.append(name)
# If both alpha and beta are specified to specific values, the specified values are used for configuration.
anti_config = AntiOutlierConfig(anti_method='m6',
                                disable_anti_names=disable_names,
                                flex_config={'alpha': 0.75,
                                             'beta': 0.1})
anti_outlier = AntiOutlier(model, calib_data=dataset_calib, cfg=anti_config)
anti_outlier.process() 
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0') 
calibrator.run(int_infer=False) 
calibrator.save(quant_weight_save_path)
```
