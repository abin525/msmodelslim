## export_quant_onnx

### Function
Quantization parameter configuration class, which saves the quantized ONNX model using quantization algorithms encapsulated by the Calibrator class.

### Prototype
```python
export_quant_onnx(model_arch, save_path, input_names=None, fuse_add=True, save_fp=False)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
|model_arch|Input|Model structure name.|Mandatory.<br>Data type: string.|
|save_path|Input|Path for saving the quantized model.|Mandatory.<br>Data type: string.|
|input_names|Input|Input name of the ONNX model. If there are *N* inputs, enter *N* names.|Optional.<br>Data type: list[str].<br>By default, the ONNX name is in the sequence of "input.1, input.2, ..., and input.*N*". The number increases based on the number of model inputs.|
|fuse_add|Input|Whether to fuse quantization bias of the quantized model exported.|Optional.<br>Data type: bool<br>The default value is **True**.|
|save_fp|Input|Indicates whether to retain the ONNX model before quantization.|Optional.<br>Data type: bool<br>The default value is False.|

### Example
```python
from msmodelslim.pytorch.quant.ptq_tools import QuantConfig, Calibrator
disable_names = []
input_shape = [1, 3, 224, 224]
quant_config = QuantConfig(disable_names=disable_names, amp_num=0, input_shape=input_shape)
calibrator = Calibrator(model, quant_config)
calibrator.run()
calibrator.export_quant_onnx("model", "./output", ["input.1"])
```
