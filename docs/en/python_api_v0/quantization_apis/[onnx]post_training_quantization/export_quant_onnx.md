## export_quant_onnx

### Function
Quantization parameter configuration class, which saves the quantized ONNX model using quantization algorithms encapsulated by the Calibrator class.

### Prototype
```python
export_quant_onnx(save_path, fuse_add=True, use_external=False)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| save_path | Input| Path for saving the quantized model.| Mandatory.<br>Data type: string|
| fuse_add | Input| Whether to fuse quantization bias of the quantized model exported.| Optional.<br>Data type: bool<br>Default value: **True**.|
| use_external | Input| Whether to use an extra data storage model. If the size of the model to be saved is too large (greater than 2 GB), enable this parameter to use the additional data model for storage.| Optional.<br>Data type: bool<br>Default value: **False**.|


### Example
```python
from msmodelslim.onnx.squant_ptq import OnnxCalibrator, QuantConfig 
quant_config = QuantConfig(disable_names=[],
                     quant_mode=0,
                     amp_num=0)
output_model_path="/home/xxx/Resnet50/resnet50_quant.onnx" # Set it based on the actual situation.
calibrator = OnnxCalibrator(input_model_path, quant_config)
calibrator.run() 
calibrator.export_quant_onnx(output_model_path)
```
