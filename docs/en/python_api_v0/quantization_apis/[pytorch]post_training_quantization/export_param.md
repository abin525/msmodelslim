## export_param

### Description
Stores the input and weight quantization parameters of Conv2dQuantizer and LinearQuantizer as an .npy file for subsequent inference. The information to be obtained includes input scale, input offset, weight scale, weight offset, and quantization weight.
### Prototype
```python
export_param(save_path)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| save_path | Return value| Path for storing quantization parameters| Mandatory. Data type: string.|



### Example
```python
from msmodelslim.pytorch.quant.ptq_tools import QuantConfig, Calibrator
disable_names = []
input_shape = [1, 3, 224, 224]
quant_config = QuantConfig(disable_names=disable_names, amp_num=0, input_shape=input_shape)
calibrator = Calibrator(model, quant_config)
calibrator.run()
calibrator.export_param("./output")
```
