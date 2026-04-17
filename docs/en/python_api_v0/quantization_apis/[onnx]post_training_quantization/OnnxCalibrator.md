## OnnxCalibrator

### Function
Quantization parameter configuration class, which encapsulates quantization algorithms by using the Calibrator class.

### Prototype
```python
OnnxCalibrator(input_model, cfg: QuantConfig, calib_data=None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| input_model | Input| Storage path and file name of the model to be quantized.| Mandatory.<br>Data type: string|
| cfg | Input| Configured QuantConfig class.| Mandatory.<br>Data type: QuantConfig.|
| calib_data | Input| Model training data. You can input real data or virtual data for label-free quantization.| Optional.<br>Data type: list. The default value is **[]**.<br>For a single-input model, set this parameter to [[input1]]. For a multi-input model, set this parameter to [[input1,input2,input3]].<br>(1) In the single-input scenario, you do not need to input data. When the model supports a single input in float format and the input shape is specified, the label-free quantization process is automatically called.<br>(2) For models with multiple inputs or models that require customized input formats, you must manually input data to implement label-free quantization. Example template: calib_data = \[[np.random.random(size=(1, 3, 127, 127)).astype(np.float32), np.random.random(size=(1, 3, 255, 255)).astype(np.float32)]].|

### Example
```python
from msmodelslim.onnx.squant_ptq import OnnxCalibrator, QuantConfig 
quant_config = QuantConfig(disable_names=[],
                     quant_mode=0,
                     amp_num=0)
input_model_path="/home/xxx/Resnet50/resnet50_pytorch.onnx" # Set it to the actual path.
calib = OnnxCalibrator(input_model_path, quant_config)
```
