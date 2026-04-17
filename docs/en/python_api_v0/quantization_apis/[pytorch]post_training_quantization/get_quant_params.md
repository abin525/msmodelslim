## get_quant_params

### Description
Obtains the inputs and weights of Conv2dQuantizer and LinearQuantizer for subsequent inference. The parameters include the quantized input scale (input_scale), quantized input offset (input_offset), quantized weight scale (weight_scale), quantized weight offset (weight_offset), and quantized weight (quant_weight). Finally, these parameters are returned as a dictionary.

### Prototype
```python
get_quant_params()
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| input_scale | Return value| Input quantization scale| Data type: dict.|
| input_offset | Return value| Input quantization offset| Data type: dict.|
| weight_scale | Return value| Quantization weight scale| Data type: dict.|
| weight_offset | Return value| Quantization weight offset| Data type: dict.|
| quant_weight | Return value| Quantized weights.| Data type: dict.|


### Example
```python
from msmodelslim.pytorch.quant.ptq_tools import QuantConfig, Calibrator
disable_names = []
input_shape = [1, 3, 224, 224]
quant_config = QuantConfig(disable_names=disable_names, amp_num=0, input_shape=input_shape)
calibrator = Calibrator(model, quant_config)
calibrator.run()
input_scale, input_offset,weight_scale, weight_offset, quant_weight = calibrator.get_quant_params()
```
