## save()

### Function
Quantization parameter configuration class, which saves the quantized weights and related parameters using quantization algorithms encapsulated by the calibrator class.

Note: Deserialization risks may occur during the storage of quantization parameters. Therefore, the permission on the folder for storing the quantization result is set to 750, the permission on the quantization weight file is set to 400, and the permission on the quantization weight description file is set to 600 during the storage process to mitigate the risks.

### Prototype
```python
calibrator.save(output_path, safetensors_name=None, json_name=None, save_type=None, part_file_size=None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| output_path | Input| Path for saving the quantized weights and related parameters.| Mandatory.<br>Data type: string|
| safetensors_name | Input| Name of the quantized weight file in the safetensors format.| Optional.<br>Data type: string.|
| json_name | Input| Name of the quantized weight description file in the safetensors format.| Optional.<br>Data type: string.|
| part_file_size | Input| Size of each part when the quantized weights are saved in the safetensors format. The unit is GB.| Optional.<br>Data type: int.<br>The default value is None, indicating that the function of saving data in segments is disabled.|
| save_type | Input| Saving format of the quantized weight.| Optional.<br>The data type is list and the element type is string.<br>The default value is ["safe_tensor"], indicating that the quantized weights are saved in the safetensors format.|

### Parameter description
- part_file_size
<br>If this parameter is set to an integer greater than 0, the function of saving data in segments is enabled. The data will be segmented based on the specified value (GB). The actual size of the saved weights may be slightly greater than the specified value.
- save_type
<br>This parameter can be set to "numpy", "safe_tensor", or "ascendV1". You need to select a value based on the actual situation of the model weights.
<br>(1) If this parameter is set to "numpy", only the quantized weights are exported in the .npy format. `Note: If the quantization type is W4A8_DYNAMIC, an error will be reported when the weights are saved in the "numpy" format.`
<br>(2) If this parameter is set to "safe_tensor", only the quantized weights are exported in the safetensors format and the quantization description file is exported in the JSON format. The safetensors weight file contains floating-point weights, quantization weights, quantization weights used by the quantization layer, and original floating-point weights used by the unquantized layer. The JSON description file contains all modules of the model and specifies the quantization or floating-point type of the module, for example, FLOAT, W8A8 and W8A16.
<br>(3) If this parameter is set to ascendV1, the model weights are the same as those exported using safe_tensor, but the config.json and quant_model_description_{quant_type}.json files are slightly modified. `Note: When the quantization type is W4A16, the weights are packed by default. `The changes in the configuration file are as follows: The content of the config.json file is the same as that of the floating-point weights. In addition, the quant_model_description_{quant_type}.json file is renamed quant_model_description.json, and a version description is added.

### Example
Configure all parameters during QuantConfig initialization as required.
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
quant_config = QuantConfig(dev_type='cpu', pr=0.5, mm_tensor=False)
model = AutoModel.from_pretrained('/chatglm2-6b', local_files_only=True, torch_dtype=torch.float32).cpu() # Set it to the actual model path.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')
calibrator.run(int_infer=False) 
calibrator.save(quant_weight_save_path)
```
