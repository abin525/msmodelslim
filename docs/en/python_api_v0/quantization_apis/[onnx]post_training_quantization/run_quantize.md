## run_quantize

### Function
Quantizes a model provided by the user based on the configured quantization parameters and saves the quantized model.

### Prototype
```python
run_quantize(input_model_path, output_model_path, quant_config)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| input_model_path | Input| Storage path and file name of the model to be quantized.| Mandatory.<br>Data type: string|
| output_model_path | Input| Storage path and file name of the quantized model.| Mandatory.<br>Data type: string|
| quant_config | Input| Quantization configuration instance generated based on QuantConfig.| Mandatory.<br>QuantConfig.|

### Example
```python
from msmodelslim.onnx.post_training_quant import QuantConfig, run_quantize
def custom_read_data():
    calib_data = []
    # TODO: Read the dataset, preprocess the data, and save the data to calib_data.
    return calib_data
calib_data = custom_read_data() 
quant_config = QuantConfig(calib_data=calib_data, amp_num=5)
input_model_path="/home/xxx/Resnet50/resnet50_pytorch.onnx" # Set it to the actual path.
output_model_path="/home/xxx/Resnet50/resnet50_quant.onnx" # Set it to the actual path.
run_quantize(input_model_path,output_model_path,quant_config)
```
